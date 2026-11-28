# OCR notebooks

Fine-tuning notebooks for all three models are in [`../colab/ocr_finetune/`](../colab/ocr_finetune/README.md).

- [ocr_colab_comparison.ipynb](ocr_colab_comparison.ipynb): runs pretrained EasyOCR and TrOCR on the
  271 validation crops with the frozen line layout on a Colab GPU. It saves raw text, timing and
  errors; it does not train models or calculate accuracy.

## OCR fine-tuning with generated EDS lines

[ocr_finetune_eds.ipynb](ocr_finetune_eds.ipynb) (reads inputs from a mounted
Google Drive) and [ocr_finetune_eds_no_drive.ipynb](ocr_finetune_eds_no_drive.ipynb)
(downloads the same inputs from the team's public Drive folder and checks their
SHA-256) fine-tune PaddleOCR on the round 1 real lines plus lines cut from
AI-generated sign images. The 25 November run is recorded in
[eds-20261125-123556](../training/eds-20261125-123556/README.md).
