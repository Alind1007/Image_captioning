# AudioEase

A document reader for scientific papers, built by Alind Sharma and Atrishi Jha. AudioEase combines OCR, image captions and spoken math so a listener can follow material that plain text extraction misses.

**[Try an equation in your browser](https://alind1007.github.io/ai/projects/audioease/)** · [See the pipeline](docs/uml1.jpg) · [Read the project notes](docs/project-notes.md)

## Can you hear where a root ends?

| Equation | Structured reading |
| --- | --- |
| $\sqrt{x}+y$ | square root of x **end root** plus y |
| $\sqrt{x+y}$ | square root of x plus y **end root** |

Change the braces, inspect the expression tree, then press **Listen**. The demo uses [Mathphrase](https://github.com/Alind1007/mathphrase/tree/02e70aa49fd062013c32d29e9f34c894bf83a11a/js) and a local English voice. Four examples include eSpeak NG recordings for devices without a voice. No uploads, inference server or model downloads are involved.

To run the demo locally, start `python -m http.server 8000` in this folder and open [localhost:8000/demo/](http://localhost:8000/demo/). The bundled browser library retains its [MIT license](demo/LICENSE).

## What the research prototype adds

1. [Document processing](main.py) combines text and visual material from a PDF.
2. [Image captioning](image_to_text.py) describes figures. [Equation processing](equation_to_text.py) turns mathematical notation into speech text.
3. The speech stage generates audio. Listen to the [original sample](docs/sample.wav) or explore the [frontend](frontend).

The browser demo isolates equation reading. The full research code depends on local Python packages, OCR resources and model checkpoints. Captions can omit details and an incorrect transcription can change the meaning of an equation. Check important material against the original.

## Test the equation adapter

From the repository root, use Python 3.10+ and Git to test the same Mathphrase revision used in the demo. The tests mock the OCR libraries so you can check the readings without downloading model weights.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install "git+https://github.com/Alind1007/mathphrase.git@02e70aa49fd062013c32d29e9f34c894bf83a11a"
python -m unittest -v test_equation_reading
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. All three tests should run. Two are skipped if Mathphrase is missing. The adapter falls back to the original reader when Mathphrase is unavailable or cannot parse a command.

## Resources for the full PDF reader

The prototype loads models and opens an audio device at startup. Check these dependencies before running `python main.py` and choosing a document from the menu.

| Stage | Local requirements | Models and resources |
| --- | --- | --- |
| PDF and equations | PyMuPDF, Pillow, NumPy, pytesseract, EasyOCR, pix2tex, num2words | Tesseract executable on your path, EasyOCR and LaTeX-OCR weights |
| Figures | PyTorch, torchvision, Transformers, Matplotlib, Requests | `Salesforce/blip-image-captioning-base` and `gpt2` |
| Speech | Transformers, PyTorch, SoundFile, pygame and a working audio output | `microsoft/speecht5_tts`, `Atrishi/speecht5_tts_voxpopuli_nl`, `microsoft/speecht5_hifigan` and `facebook/mms-tts-eng` |

The first run may need internet access to download checkpoints. The research environment has no pinned dependency set. The adapter tests cover equation wording only. Check OCR, captions and audio separately against a known PDF.

See [workflow notes](docs/Workflow.txt), the [presentation](docs/presentation.pptx) and the [second system diagram](docs/uml2.jpg).
