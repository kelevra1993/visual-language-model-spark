"""
Abstract base class of the model of every task (detector, image classifier, semantic segmenter, sequence models): the
backbone stored in 'self.backbone' and the architecture diagnostics printed by the trainer at the start of a run
(summary and receptive field). Used by the model registry, the trainers, model loading and
the exports.
"""

from abc import ABC, abstractmethod
from torch import nn
from typing import Dict

from vision_training.utilities.console_tables import build_summary_table, print_summary_panel


class TaskModel(nn.Module, ABC):
    """
    Base class of the networks of every task of the repository (object detector, image classifier, semantic
    segmenter, sequence models).

    Every task model is built around the shared Backbone, always stored in 'self.backbone' so that a backbone trained
    for one task can initialise another one, and its forward pass returns a dictionary whose keys ending in '_loss'
    are summed by the trainer into the total loss. This class provides the architecture diagnostics the trainer
    prints at the start of a run, the backbone receptive field, so that every task model gets it without copying
    it.
    """

    # Header of the column of the receptive field panel holding the annotation of the blocks feeding the heads
    BLOCK_ANNOTATION_NAME = "Annotation"

    @abstractmethod
    def print_summary(self) -> None:
        """
        Prints the architecture summary of the model at the start of a training run, so that the user can check the
        feature map sizes and head structures before the training starts.
        """

    @abstractmethod
    def get_size_components(self) -> Dict[str, nn.Module]:
        """
        Lists the main components of the model, the whole model being given last, so that their parameters can be
        counted apart (the tutorial figures give the parameters of every component).

        Returns:
            Dict[str, nn.Module]: The display name and module of every component.
        """

    def get_detection_block_annotations(self) -> Dict[str, str]:
        """
        Gives, for the backbone blocks feeding task heads, a value written in an extra column of the receptive field
        panel, named by BLOCK_ANNOTATION_NAME (for instance the anchor scales assigned to a detection block). Models
        without such information keep this default, which annotates nothing.

        Returns:
            Dict[str, str]: The annotation of every annotated block, keyed by block number.
        """
        return {}

    def print_receptive_field_summary(self) -> None:
        """
        Prints the Backbone Receptive Field panel: one table row per Backbone block describing its output (its max
        pooling, or its last convolution when the block has no pooling), with its size, stride and receptive field,
        the blocks feeding the task heads in bold green with their annotation, if any. The layers inside a block are
        left out to keep the panel short.

        This diagnostic (enabled by 'diagnosis_modes.compute_receptive_field') shows, for each such block, the
        receptive field next to the information given by get_detection_block_annotations: for the object detector,
        the anchor scales assigned to the block, since anchors much larger than the receptive field cannot be fully
        observed by their feature map cell.
        """
        receptive_field_information = self.backbone.compute_receptive_field_information()
        block_annotations = self.get_detection_block_annotations()
        input_image_size = self.backbone.input_image_size

        # Keep the last spatial layer of every block (its max pooling, or its last convolution without one), the
        # layers being listed in order so that the last one of a block overwrites the earlier ones
        block_outputs = {}
        for layer_information in receptive_field_information:
            block_outputs[layer_information["block_number"]] = layer_information

        # One row per block output, the blocks feeding the heads in bold green with their annotation in its own column
        rows, row_styles = [], []
        for layer_information in block_outputs.values():
            output_size = layer_information["output_size"]
            row = [str(layer_information["block_number"]), layer_information["name"],
                   f"{output_size}x{output_size}x{layer_information['output_channels']}",
                   str(layer_information["stride"]), str(layer_information["receptive_field"])]
            if block_annotations:
                row.append(block_annotations.get(str(layer_information["block_number"]), ""))
            rows.append(row)
            row_styles.append("bold green" if layer_information["is_detection_block_output"] else None)
        column_names = ["Block", "Layer", "Output", "Stride", "Receptive Field"]
        if block_annotations:
            column_names.append(self.BLOCK_ANNOTATION_NAME)
        table = build_summary_table(column_names=column_names, rows=rows,
                                    right_aligned_columns=["Stride", "Receptive Field"], row_styles=row_styles)

        # Squeeze-and-Excitation pools over the whole feature map, which the convolutional receptive field ignores
        notes = (["[bold yellow]Squeeze-and-Excitation adds global image context, not counted in the receptive fields "
                  "above.[/bold yellow]"] if self.backbone.squeeze_and_excite else [])
        print_summary_panel(title="Backbone Receptive Field", border_style="magenta",
                            settings={"Input": f"{input_image_size}x{input_image_size}"}, tables=[table], notes=notes)
