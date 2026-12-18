# Deploy-AI-SAIDE-IIT-Ropar

## Model Conversion & Interoperability — Session Artifacts

Hands-on notebooks for the **DeployAI Winter School 2026**, School of AI & Data Engineering, **IIT Ropar**.

**Session facilitator:** Rahul Pathak

Learn why model conversion matters, build an image classifier with PyTorch, export it to ONNX, verify its predictions, and compare inference performance using ONNX Runtime.

## Learning Path

The material follows three questions:

- **Why?** Why might a trained model need conversion before deployment?
- **What?** What are model interoperability, ONNX, and ONNX Runtime?
- **How?** How do we export, validate, and benchmark a model?

## Notebooks

Complete the notebooks in order.

| Notebook | Topics |
|---|---|
| `01_why_model_conversion.ipynb` | Portability, interoperability, deployment requirements, and conversion limitations |
| `02_pytorch_image_classifier.ipynb` | Explore Fashion-MNIST, train a small neural network, evaluate predictions, and save weights |
| `03_model_conversion_onnx.ipynb` | Export to ONNX, inspect the graph, run inference, and verify numerical agreement |
| `04_benchmarking_inference.ipynb` | Compare CPU inference latency and throughput across batch sizes |

Each coding step includes a short explanation followed by executable code.

## Run on Google Colab

The notebooks have been tested on **Google Colab with a CPU runtime**. No powerful laptop, GPU, paid subscription, or local Python installation is required.

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Open notebook → GitHub**.
3. Paste this repository URL:
   `https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar`
4. Select a notebook and save a copy in Drive to retain your changes.
5. Under **Runtime → Change runtime type**, select **CPU / no accelerator**.
6. Run the cells from top to bottom.

Internet access is needed for package installation and dataset downloads. Free Colab runtime availability and duration are subject to Google's limits.

## Carrying Files Between Notebooks

Colab notebooks do not necessarily share files or runtime state. Follow the download and upload cells provided in each notebook.

| Notebook | Input | Downloaded output |
|---|---|---|
| 01 | None | None |
| 02 | None | `fashion_classifier.pt` |
| 03 | Upload the checkpoint from Notebook 02 | `fashion_model_bundle.zip` |
| 04 | Upload the bundle from Notebook 03 | `benchmark_results.zip` |

Keep the original filenames. Download your artifacts before disconnecting: Colab runtime storage is temporary. Only load checkpoints and bundles from trusted sources.

## Important Takeaways

- ONNX is a model format; ONNX Runtime is an inference engine.
- Conversion does not require retraining in this workflow.
- Preprocessing and class-name order must remain consistent.
- Successful export alone does not establish correct inference.
- Conversion does not guarantee faster execution or lower memory usage.
- Benchmark results depend on hardware, software versions, batch size, and measurement settings.
- Model file size is not runtime memory usage.

## Dataset

These examples use [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), a dataset of 28 × 28 grayscale clothing images from ten classes.

> Correctness is a requirement. Performance is an experiment.
