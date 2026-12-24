"""
Model of the self-supervised task, trained with the method of 'ProjectionHead.method': SelfSupervisedModel chains the
shared Backbone and a global pooling giving the representation of every image, its image token, then the heads of the
method. For DINO, two prototype heads, one for the image tokens and one for the patch tokens of the final feature map:
the model gives the targets of the teacher when it is the moving average of the weights (compute_teacher_targets) and
the losses of the student when it is the trained model (compute_dino_losses). For LeJEPA, one projection head on the
image tokens, whose embeddings give the prediction and SIGReg losses without teacher (compute_lejepa_losses).
Registered in model_registry.py for the "self_supervised" task, wrapped by inference_encoder.py for the exports, and
its backbone initialises the other tasks through 'Backbone.pretrained'.
"""

import torch

from torch import nn
from typing import Any, Dict, List, Optional, Tuple

from vision_training.data.augmentations import NUMBER_VIEWS
from vision_training.losses.self_supervised_losses import (compute_dino_loss, compute_embedding_standard_deviation,
                                                           compute_gram_loss, compute_ibot_loss, compute_koleo_loss,
                                                           compute_prediction_loss, compute_sigreg_loss,
                                                           compute_sinkhorn_knopp_targets)
from vision_training.models.backbones.backbone import build_backbone
from vision_training.models.classification.classification_head import build_global_pooling, compute_pooled_features
from vision_training.models.components.convolution_block import BATCH_NORMALIZATION_MOMENTUM
from vision_training.models.self_supervised.prototype_head import ProjectionHead, PrototypeHead, print_heads_summary
from vision_training.models.task_model import TaskModel

# Methods of 'ProjectionHead.method' training the self-supervised model
SELF_SUPERVISED_METHODS = ["dino", "lejepa"]


class SelfSupervisedModel(TaskModel):
    """
    Model of the self-supervised task: the shared Backbone extracts the final feature map of an image, and a global
    pooling reduces it to the representation of the image, the image token of its method ('ProjectionHead.method').
    With DINO, a DINO head scores the image token of a view against learned prototypes, an iBOT head does the same for
    the patch tokens, the positions of the final feature map, and a learned mask token replaces the patch tokens hidden
    from the student at the first attention block of the backbone: the trained model is the student
    (compute_dino_losses) and its moving average the teacher (compute_teacher_targets), run by the trainer. With
    LeJEPA, a projection head maps the image token of a view to its embedding, and the trained model alone gives the
    losses (compute_lejepa_losses), on a backbone with or without attention blocks.

    Output of the forward pass: the 'representations' [B, F] of the images.
    """

    def __init__(self, configuration: Dict[str, Any], device: torch.device = None, dtype: torch.dtype = None) -> None:
        """
        Builds the backbone, the global pooling and the heads of the method from the configuration.

        Args:
            configuration (Dict[str, Any]): The model configuration (Data, Backbone and ProjectionHead sections).
            device (torch.device): The device of the parameters.
            dtype (torch.dtype): The precision of the parameters.

        Raises:
            ValueError: If the method is not one of SELF_SUPERVISED_METHODS, if the final feature map is flattened, the
                image token then changing its size with the size of the view, or, for the DINO method, if the backbone
                has no attention block.
        """
        super(SelfSupervisedModel, self).__init__()
        self.device = device
        self.dtype = dtype
        self.head_configuration = configuration["ProjectionHead"]
        self.method = self.head_configuration["method"]
        if self.method not in SELF_SUPERVISED_METHODS:
            raise ValueError(f"'ProjectionHead.method' must be one of {SELF_SUPERVISED_METHODS}, got "
                             f"{self.method!r}.")
        if self.head_configuration["global_pooling"] == "flatten":
            raise ValueError("The self-supervised methods pool the final feature map of views of two sizes into "
                             "their image token: 'ProjectionHead.global_pooling' must be \"average\" or \"max\", "
                             "not \"flatten\".")

        # Shared feature extractor, the channels of its final feature map giving the size of the representation
        self.backbone = build_backbone(backbone_configuration=configuration["Backbone"],
                                       input_image_size=configuration["Data"]["image_settings"]["size"],
                                       device=device, dtype=dtype)
        self.representation_size = compute_pooled_features(global_pooling=self.head_configuration["global_pooling"],
                                                           backbone=self.backbone)

        # Global pooling of the final feature map, and the side of the final feature map of a global view, the grid of
        # the token masks of DINO and of the patch similarities of the evaluation
        self.global_pooling = build_global_pooling(global_pooling=self.head_configuration["global_pooling"])
        self.token_grid_size = self.backbone.compute_receptive_field_information()[-1]["output_size"]

        # Heads of the method
        if self.method == "dino":
            self.build_dino_heads()
        else:
            self.build_lejepa_head()

    def get_head_arguments(self) -> Dict[str, Any]:
        """
        Gives the settings shared by the heads of both methods, read from the 'ProjectionHead' section: the layers,
        the normalization of the hidden layers, and the device and precision of the parameters.

        Returns:
            Dict[str, Any]: The arguments of ProjectionHead, without the size of its tokens.
        """
        return {"fully_connected": self.head_configuration["fully_connected"],
                "fully_connected_normalization": self.head_configuration["fully_connected_normalization"],
                "batch_normalization_momentum": BATCH_NORMALIZATION_MOMENTUM, "device": self.device,
                "dtype": self.dtype}

    def build_dino_heads(self) -> None:
        """
        Builds the parts of the DINO method read by its losses: the DINO head of the image tokens, the iBOT head of
        the patch tokens, both with the layers of 'ProjectionHead.fully_connected' and the prototypes of
        'ProjectionHead.dino.number_prototypes', and the mask token replacing the patch tokens hidden from the student
        at the first attention block of the backbone, zero at the start as in DINOv2.

        Raises:
            ValueError: If the backbone has no attention block for the mask token.
        """
        final_channels = self.backbone.compute_receptive_field_information()[-1]["output_channels"]
        head_arguments = {**self.get_head_arguments(),
                          "number_prototypes": self.head_configuration["dino"]["number_prototypes"]}

        # Head of the image tokens, head of the patch tokens, and the token hiding a patch from the student
        self.dino_head = PrototypeHead(input_features=self.representation_size, **head_arguments)
        self.ibot_head = PrototypeHead(input_features=final_channels, **head_arguments)
        self.mask_token = nn.Parameter(data=torch.zeros(size=(self.backbone.get_mask_token_channels(),),
                                                        device=self.device, dtype=self.dtype))

    def build_lejepa_head(self) -> None:
        """
        Builds the only part the LeJEPA method adds to the backbone: the projection head mapping the image token of a
        view to its embedding, with the layers of 'ProjectionHead.fully_connected', the last one giving the size of
        the embedding. The method has no prototypes, no patch head and no mask token.
        """
        self.projection_head = ProjectionHead(input_features=self.representation_size, **self.get_head_arguments())

    def represent(self, images: torch.Tensor) -> torch.Tensor:
        """
        Computes the representation of every image, the pooled final feature map of the backbone, without the
        prototype heads: the vector compared by the evaluation and returned by the exported InferenceEncoder.

        Args:
            images (torch.Tensor): The [N, 3, H, W] float BGR images in [0, 255].

        Returns:
            torch.Tensor: The [N, F] representations.
        """
        final_feature_map, _ = self.backbone(input_tensor=images)
        return self.global_pooling(input=final_feature_map)

    def compute_tokens(self, images: torch.Tensor,
                       token_masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the tokens of the DINO method for a batch of views: the image token of every view, its pooled final
        feature map, and its patch tokens, the positions of the final feature map row after row. With token masks,
        the mask token replaces the hidden positions at the first attention block of the backbone (the student);
        without them the backbone sees the whole views (the teacher, and the local views of the student).

        Args:
            images (torch.Tensor): The [N, 3, H, W] float BGR views in [0, 255].
            token_masks (Optional[torch.Tensor]): The [N, h, w] boolean masks of the positions of the final feature
                map hidden from the attention blocks, or None to hide none. Defaults to None.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The [N, F] image tokens and the [N, h * w, C] patch tokens.
        """
        final_feature_map, _ = self.backbone(input_tensor=images, token_masks=token_masks,
                                             mask_token=self.mask_token if token_masks is not None else None)
        return (self.global_pooling(input=final_feature_map),
                final_feature_map.flatten(start_dim=2).transpose(dim0=1, dim1=2))

    @torch.no_grad()
    def compute_teacher_targets(self, global_views: torch.Tensor, token_masks: torch.Tensor,
                                temperature: float) -> Dict[str, torch.Tensor]:
        """
        Computes the targets of the DINO method, called by the trainer on the teacher, the moving average of the
        weights of the model, in evaluation mode: the teacher sees the whole global views, scores their image tokens
        with its DINO head and the patch tokens hidden from the student with its iBOT head, and both sets of scores
        become targets by the Sinkhorn-Knopp normalization at the teacher temperature
        (compute_sinkhorn_knopp_targets), the image tokens of both views together.

        Args:
            global_views (torch.Tensor): The [2 * N, 3, H, W] global views of N images, every first view then every
                second view.
            token_masks (torch.Tensor): The [2 * N, h, w] boolean masks of the positions hidden from the student.
            temperature (float): The teacher temperature of the iteration.

        Returns:
            Dict[str, torch.Tensor]: The [2, N, K] 'image_targets' of both views of the images, the [M, K]
                'patch_targets' of the M hidden positions, in the order of the flattened masks, and the
                [2 * N, h * w, C] 'patch_tokens' of the whole global views, which the Gram loss is measured
                against before the Gram anchoring starts, without gradient.
        """
        number_images = global_views.shape[0] // NUMBER_VIEWS
        image_tokens, patch_tokens = self.compute_tokens(images=global_views)
        image_targets = compute_sinkhorn_knopp_targets(teacher_logits=self.dino_head(tokens=image_tokens),
                                                       temperature=temperature)
        patch_targets = compute_sinkhorn_knopp_targets(
            teacher_logits=self.ibot_head(tokens=patch_tokens[token_masks.flatten(start_dim=1)]),
            temperature=temperature)
        return {"image_targets": image_targets.unflatten(dim=0, sizes=(NUMBER_VIEWS, number_images)),
                "patch_targets": patch_targets, "patch_tokens": patch_tokens}

    def compute_dino_losses(self, global_views: torch.Tensor, local_views: Optional[torch.Tensor],
                            token_masks: torch.Tensor, image_targets: torch.Tensor, patch_targets: torch.Tensor,
                            gram_patch_tokens: Optional[torch.Tensor] = None,
                            train_gram_loss: bool = True) -> Dict[str, torch.Tensor]:
        """
        Computes the losses of the DINO method, called by the trainer on the trained model, the student: it sees the
        global views with the positions of the token masks hidden, and the local views whole, in a second pass of the
        backbone at their smaller size. The image tokens of every view are scored by the DINO head in one pass, the
        hidden patch tokens by the iBOT head, and the scores are compared with the targets of the teacher: the DINO
        loss of the global views (a view against the other view of the image), the DINO loss of the local views
        (against both global views), the iBOT loss of the hidden positions, and the KoLeo regularizer of the image
        tokens of each global view, averaged over the two. With the patch tokens of the Gram teacher, the Gram loss
        compares the patch similarities of the student on its masked global views with theirs, the student being
        trained on it or, for a Gram loss weighing nothing in the total loss, only measured against it. The trainer
        weights the losses (SelfSupervisedTrainer.get_loss_weights).

        Args:
            global_views (torch.Tensor): The [2 * N, 3, H, W] global views of N images, every first view then every
                second view.
            local_views (Optional[torch.Tensor]): The [L * N, 3, h, w] local views, every first local view first, or
                None for a run without local views.
            token_masks (torch.Tensor): The [2 * N, h, w] boolean masks of the positions hidden from the student.
            image_targets (torch.Tensor): The [2, N, K] targets of the teacher for the image tokens.
            patch_targets (torch.Tensor): The [M, K] targets of the teacher for the hidden positions.
            gram_patch_tokens (Optional[torch.Tensor]): The [2 * N, h * w, C] patch tokens of the Gram teacher on the
                global views, or None without Gram anchoring. Defaults to None.
            train_gram_loss (bool): False to compute the Gram loss on patch tokens cut from the gradients, when its
                weight is 0, so that measuring it changes nothing in the training. Defaults to True.

        Returns:
            Dict[str, torch.Tensor]: The 'dino_global_loss', 'ibot_loss' and 'koleo_loss', the 'dino_local_loss' with
                local views, the 'gram_loss' with the patch tokens of the Gram teacher, and the
                'image_token_standard_deviation' of the image tokens of the first views, watching the collapse.
        """
        number_images = global_views.shape[0] // NUMBER_VIEWS

        # Student on the masked global views, then on the local views at their own size
        global_image_tokens, global_patch_tokens = self.compute_tokens(images=global_views, token_masks=token_masks)
        image_tokens = [global_image_tokens]
        if local_views is not None:
            image_tokens.append(self.compute_tokens(images=local_views)[0])

        # Prototype scores of the image tokens of every view in one pass, and of the hidden patch tokens
        image_logits = self.dino_head(tokens=torch.cat(tensors=image_tokens, dim=0))
        global_logits = image_logits[:global_image_tokens.shape[0]].unflatten(dim=0,
                                                                              sizes=(NUMBER_VIEWS, number_images))
        patch_logits = self.ibot_head(tokens=global_patch_tokens[token_masks.flatten(start_dim=1)])

        # Image-level loss between the two global views, patch-level loss, and the spread of the image tokens
        view_image_tokens = global_image_tokens.unflatten(dim=0, sizes=(NUMBER_VIEWS, number_images))
        outputs = {"dino_global_loss": compute_dino_loss(student_logits=global_logits,
                                                         teacher_targets=image_targets, ignore_same_view=True),
                   "ibot_loss": compute_ibot_loss(student_logits=patch_logits, teacher_targets=patch_targets,
                                                  token_masks=token_masks),
                   "koleo_loss": sum(compute_koleo_loss(embeddings=view_tokens)
                                     for view_tokens in view_image_tokens) / NUMBER_VIEWS}

        # Image-level loss of every local view against both global views
        if local_views is not None:
            local_logits = image_logits[global_image_tokens.shape[0]:].unflatten(dim=0, sizes=(-1, number_images))
            outputs["dino_local_loss"] = compute_dino_loss(student_logits=local_logits,
                                                           teacher_targets=image_targets, ignore_same_view=False)

        # Patch similarities of the student kept close to those of the Gram teacher, or only measured against them
        if gram_patch_tokens is not None:
            student_patch_tokens = global_patch_tokens if train_gram_loss else global_patch_tokens.detach()
            outputs["gram_loss"] = compute_gram_loss(student_patch_tokens=student_patch_tokens,
                                                     teacher_patch_tokens=gram_patch_tokens)
        outputs["image_token_standard_deviation"] = compute_embedding_standard_deviation(
            embeddings=view_image_tokens[0])
        return outputs

    def compute_lejepa_losses(self, global_views: torch.Tensor, local_views: Optional[torch.Tensor],
                              direction_seed: int) -> Dict[str, torch.Tensor]:
        """
        Computes the losses of the LeJEPA method, called by the trainer on the trained model, the only network of the
        method: it sees the global views, then the local views in a second pass of the backbone at their smaller size,
        and the projection head maps the image tokens of every view to their embeddings in one pass, its batch
        normalization reading the views of the whole batch. The prediction loss pulls the embedding of every view
        towards the mean embedding of the global views of its image (compute_prediction_loss), and the SIGReg loss
        keeps the embeddings of every view spread like a Gaussian law (compute_sigreg_loss). The trainer weights the
        two losses (SelfSupervisedTrainer.get_loss_weights).

        Args:
            global_views (torch.Tensor): The [2 * N, 3, H, W] global views of N images, every first view then every
                second view.
            local_views (Optional[torch.Tensor]): The [L * N, 3, h, w] local views, every first local view first, or
                None for a run without local views.
            direction_seed (int): The seed of the random directions of the SIGReg loss, the training iteration.

        Returns:
            Dict[str, torch.Tensor]: The 'prediction_loss', the 'sigreg_loss' and the
                'image_token_standard_deviation' of the image tokens of the first views, watching the collapse.
        """
        number_images = global_views.shape[0] // NUMBER_VIEWS

        # Image tokens of the global views, then of the local views at their own size
        image_tokens = [self.represent(images=global_views)]
        if local_views is not None:
            image_tokens.append(self.represent(images=local_views))

        # Embeddings of every view in one pass of the head, laid out as [V, N, K] with the global views first
        embeddings = self.projection_head(tokens=torch.cat(tensors=image_tokens, dim=0)).unflatten(
            dim=0, sizes=(-1, number_images))
        return {"prediction_loss": compute_prediction_loss(embeddings=embeddings, number_global_views=NUMBER_VIEWS),
                "sigreg_loss": compute_sigreg_loss(embeddings=embeddings, seed=direction_seed),
                "image_token_standard_deviation": compute_embedding_standard_deviation(
                    embeddings=image_tokens[0][:number_images])}

    def list_gradient_clipping_groups(self) -> List[List[nn.Parameter]]:
        """
        Lists the parameters of the DINO method whose gradients the trainer clips together, each group to its own
        norm as DINOv2 clips its backbone and each of its heads: the backbone with the mask token, the DINO head and
        the iBOT head.

        Returns:
            List[List[nn.Parameter]]: The parameters of every group.
        """
        return [list(self.backbone.parameters()) + [self.mask_token], list(self.dino_head.parameters()),
                list(self.ibot_head.parameters())]

    def list_prototype_parameters(self) -> List[nn.Parameter]:
        """
        Lists the parameters of the prototypes of the DINO and iBOT heads, which the trainer leaves at their starting
        values during the first iterations ('ProjectionHead.dino.prototype_freeze_iterations').

        Returns:
            List[nn.Parameter]: The weights of the prototype layer and the scales of the prototypes of each head.
        """
        return [*self.dino_head.list_prototype_parameters(), *self.ibot_head.list_prototype_parameters()]

    def forward(self, input_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Encodes a batch of images (represent), without views nor loss: the losses compare the views of every image,
        which the trainer draws before calling compute_dino_losses or compute_lejepa_losses.

        Args:
            input_tensor (torch.Tensor): The [N, 3, H, W] float BGR images in [0, 255].

        Returns:
            Dict[str, torch.Tensor]: The [N, F] 'representations' of the images.
        """
        return {"representations": self.represent(images=input_tensor)}

    def print_summary(self) -> None:
        """
        Prints the backbone summary, then the heads of the method: pooling, size of the representation, layers,
        normalization, bottleneck size, then the prototypes of DINO or the SIGReg weight of LeJEPA, and local views.
        """
        self.backbone.print_summary()
        print_heads_summary(head_configuration=self.head_configuration, input_features=self.representation_size)

    def get_size_components(self) -> Dict[str, nn.Module]:
        """
        Lists the backbone, the heads of the method (the DINO and iBOT heads, or the LeJEPA head) and the whole
        model.

        Returns:
            Dict[str, nn.Module]: The display name and module of every component.
        """
        if self.method == "dino":
            heads = {"DINO Head": self.dino_head, "iBOT Head": self.ibot_head}
        else:
            heads = {"LeJEPA Head": self.projection_head}
        return {"Backbone": self.backbone, **heads, "Total Model": self}
