"""
Abstract base class of the model of every task (detector, image classifier, semantic segmenter, sequence models): the
backbone stored in 'self.backbone' and the architecture diagnostics printed by the trainer at the start of a run
(summary and receptive field). Used by the model registry, the trainers, model loading and
the exports.
"""

from abc import ABC, abstractmethod
from rich.panel import Panel
from torch import nn
from typing import Dict

from vision_training.utilities.os_utilities import create_terminal_console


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
        Gives, for the backbone blocks feeding task heads, an extra line printed below them in the receptive field
        summary (for instance the anchor scales assigned to a detection block). Models without such information keep
        this default, which annotates nothing.

        Returns:
            Dict[str, str]: The annotation of every annotated block, keyed by block number.
        """
        return {}

    def print_receptive_field_summary(self) -> None:
        """
        Prints one line per Backbone block, describing its output (its max pooling, or its last convolution when the
        block has no pooling): size, stride and receptive field, highlighting the blocks feeding the task heads with
        their annotation, if any. The layers inside a block are left out to keep the panel short.

        This diagnostic (enabled by 'diagnosis_modes.compute_receptive_field') shows, for each such block, the
        receptive field next to the information given by get_detection_block_annotations: for the object detector,
        the anchor scales assigned to the block, since anchors much larger than the receptive field cannot be fully
        observed by their feature map cell.
        """
        console = create_terminal_console(width=100)

        receptive_field_information = self.backbone.compute_receptive_field_information()
        block_annotations = self.get_detection_block_annotations()
        input_image_size = self.backbone.input_image_size

        summary_text = f"[bold]Input Image Size : {input_image_size}x{input_image_size}[/bold]\n\n"

        # Keep the last spatial layer of every block (its max pooling, or its last convolution without one), the
        # layers being listed in order so that the last one of a block overwrites the earlier ones
        block_outputs = {}
        for layer_information in receptive_field_information:
            block_outputs[layer_information["block_number"]] = layer_information

        # Describe the output of every block, adding the annotation below each annotated block output and an empty
        # line between consecutive blocks so that each block stands out
        for block_index, layer_information in enumerate(block_outputs.values()):
            if block_index > 0:
                summary_text += "\n"
            output_size = layer_information["output_size"]
            layer_text = (f"Block {layer_information['block_number']} - {layer_information['name']:<14} : "
                          f"Output {output_size}x{output_size}x{layer_information['output_channels']}"
                          f" | Stride {layer_information['stride']}"
                          f" | Receptive Field {layer_information['receptive_field']}")

            if layer_information["is_detection_block_output"]:
                block_string = str(layer_information["block_number"])
                summary_text += f"[bold green]{layer_text}[/bold green]\n"
                if block_string in block_annotations:
                    summary_text += f"[bold green]  - {block_annotations[block_string]}[/bold green]\n"
            else:
                summary_text += f"{layer_text}\n"

        # Squeeze-and-Excitation pools over the whole feature map, which the convolutional receptive field ignores
        if self.backbone.squeeze_and_excite:
            summary_text += ("\n[bold yellow]Squeeze-and-Excitation adds global image context, not counted in the "
                             "receptive fields above.[/bold yellow]")

        panel = Panel(summary_text.rstrip("\n"), title="[bold]Backbone Receptive Field[/bold]", border_style="magenta")
        console.print(panel)

