# The model, and where it comes from

The model has two steps: CLIP describes a photo with 512 numbers, and a small part trained for this project turns those numbers into metal, paper or plastic.

| File | What it is |
|---|---|
| `clip.onnx` | The half of CLIP that looks at photos, 89 MB |
| `trained_part.npz` | The small part. `train_model.py` makes it |
| `internet_photos.npz` | CLIP's numbers for the photos from the internet that the small part learned from. The photos themselves are not needed any more |

## Sources

- **CLIP ViT-B/32** by OpenAI, in the small ONNX version by Xenova: `onnx/model_quantized.onnx` from https://huggingface.co/Xenova/clip-vit-base-patch32, version `6b7c523703ae26e39be4b03774966f8571c7f523`. SHA-256 of that file: `0898a3facfdb27f0a041e57649b4989cfd094e4a0040d6ae75ed69917dfc7328`. The page says MIT licence. It is 154 MB, too large for GitHub, so on 2026-12-26 the half that reads text was cut off. The rest was not changed: 46 photos gave exactly the same numbers. SHA-256 of `clip.onnx`: `3bafb242ac1d214b196526a2f60dae51aae05fcf949fbce66ab57ab75f76b032`.
- **1486 tidy photos** from [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang, MIT licence: 410 metal, 594 paper, 482 plastic. Copied from https://github.com/hasanefeuygun/recycling-bin-ai-model.
- **300 real waste photos** from [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) by S. Single, S. Iranmanesh and R. Raad (2023), CC BY 4.0 licence: 100 random photos each of metal, paper and plastic, from https://huggingface.co/datasets/shahzaibvohra/realwaste.

Every photo was used twice: as it is, and made worse to look like a photo from a small camera (320 x 240, a bit blurred, grainy, 35% to 100% of the light). The tidy and the real photos count the same together.

## How good it is

Measured on 2026-12-26 on the 300 real waste photos. The new model was judged only on photos that it had not learned from, by training on one half and testing on the other. A score can easily be off by about 5 points.

| Model | Right | Right when made blurry and grainy |
|---|---|---|
| **This model** | **86%** | **84%** |
| MobileNetV2 of the co-worker | 74% | 63% |
| MobileNetV2 that this project used before | 70% | 60% |

With half the light as well, this model was right for 80%. With the 60% rule of `sorting.py`, it was wrong for 9% of the normal photos, and "Not sure" for 11%.

**With this bin's own camera only 4 items were tried so far**, see section 10 of [findings.md](../../docs/findings.md). The model knows only metal, paper and plastic, so a glass bottle also gets one of these names, or "Not sure".
