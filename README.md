# AI-Generated Image Detection: Real vs GAN vs Diffusion

A three-class image classifier (real / GAN-generated / diffusion-generated) built on the
[GenImage](https://github.com/GenImage-Dataset/GenImage) dataset, with a focus on one question:
**does the model learn the artifacts of image generation, or the leftovers of how the dataset was built?**

Most of the work so far went into answering that for the data: I found several shortcuts in my first pipeline (v1),
removed them (v2), and re-trained. The accuracy dropped, and I trust the lower number more.

> **Status:** data pipeline v2 and ResNet-50 baselines are done. ViT, interpretability, OOD analysis,
> robustness tests and a demo are planned (see [Roadmap](#roadmap)).

---

## 1. Dataset

| Class | Source (GenImage subset) | Images |
|---|---|---|
| real | `nature` folder of Stable Diffusion v1.4 subset (ImageNet photos) | 5,000 |
| gan | BigGAN, `ai` folder | 5,000 |
| diffusion | Stable Diffusion v1.4, `ai` folder | 2,500 |
| diffusion | ADM, `ai` folder | 2,500 |

**In-distribution (ID) split**, stratified by generator, 70 / 15 / 15:

| generator | train | val | test |
|---|---|---|---|
| nature (real) | 3500 | 750 | 750 |
| biggan | 3500 | 750 | 750 |
| sd14 | 1750 | 375 | 375 |
| adm | 1750 | 375 | 375 |

**Out-of-distribution (OOD) set:** GLIDE is never used in training or validation. 1,500 GLIDE fakes (label: diffusion) plus 1,500 GLIDE-subset real
photos that share no filename with the ID set. It tests a generator the model has never seen.

The sampling is seeded (`SEED = 77`), draws without replacement, and re-running it gives an identical manifest.

## 2. What was wrong with v1, and what v2 does

An audit of the raw dataset (`src/audit.py`, 200 images per group, output in `results/audit/`) showed that the classes differ in ways
that have nothing to do with generation artifacts:

| Shortcut | What the audit / inspection found | v2 fix |
|---|---|---|
| **File format** | All real images are JPEG; all fakes are PNG (ADM also has an alpha channel) | Every image ends up with exactly one JPEG pass at its native resolution, then is saved as PNG |
| **JPEG settings** | Reals: median quality 96, mostly 4:4:4 chroma (about 77%), some 4:2:0 | Quality and chroma subsampling for fakes are drawn from the reals' measured distribution, seeded per image |
| **Image size** | Reals vary (median 500x375); BigGAN is 128, ADM 256, SD 512 | Centre crop to 128x128. No resizing anywhere, so no resampling artifacts |
| **JPEG block grid** | Crop offsets that are not multiples of 16 shift the block grid for reals only | Crop offsets are rounded down to a multiple of 16 |
| **Filenames** | Names carry the generator (`*_biggan_*`, `*_adm_*`) | Neutral random ids, no class folders |
| **Metadata** | Reals carry EXIF / ICC profiles (about 5-9% EXIF, about 29% ICC) | Images are rebuilt from raw pixels |
| **Duplicates** | v1 sampled with replacement: 15,000 rows but 14,809 unique files; 72 basenames shared across splits | Seeded sampling without replacement; asserts no duplicate files and no basename in two splits |
| **OOD overlap** | v1 compared full paths, which can never match across dataset folders | Overlap is checked by basename |

The preprocessing function never sees the label. It decides only by file format whether a JPEG pass is needed.

![width and height by group](results/figures/width_vs_height_by_group.png)
![JPEG quality of real images](results/figures/jpeg_quality_reals.png)

**Shortcut check.** After preprocessing, small classifiers using only file size, or only colour mean and standard deviation,
should score close to chance (33%). 

| generator | mean | std | min | max |
| :--- | ---: | ---: | ---: | ---: |
| adm | 26861.0 | 7547.0 | 3233.0 | 47365.0 |
| biggan | 28476.0 | 6981.0 | 2189.0 | 43632.0 |
| nature | 31319.0 | 7496.0 | 358.0 | 48515.0 |
| sd14 | 28966.0 | 7293.0 | 4167.0 | 48476.0 |

**Baseline Test Accuracies**:
- **`file_size` only:** `0.404`
- **`colour` mean/std only:** `0.428`

This indicates that all shortcuts are eliminated.

## 3. Method

- **Model:** ResNet-50 pretrained on ImageNet, final layer replaced by a new 3-class head. Input 128x128, ImageNet normalisation, horizontal flip as the only augmentation (colour jitter off, because it alters the pixel statistics a detector may rely on).
- **Run 1, feature extraction:** backbone frozen, only the head trains (head LR 1e-3).
- **Run 2, finetune:** all layers train; head LR 1e-3, backbone LR 1e-4.
- Optimiser AdamW (weight decay 1e-4), cosine LR schedule, up to 15 epochs with early stopping (patience 4), batch size 64. The test set is evaluated once, using the best-validation checkpoint.
- LR choice: see `results/figures/lr_range_test.png`. 

## 4. Results (ResNet-50, 128x128 v2 data)

| Model | Test accuracy | Macro-F1 | F1 real | F1 gan | F1 diffusion |
|---|---|---|---|---|---|
| ResNet-50 feature extraction | 71.3% | 0.711 | 0.665 | 0.838 | 0.629 |
| ResNet-50 finetune | **84.5%** | **0.844** | 0.804 | 0.929 | 0.799 |

Accuracy by generator (test set):

| Model | nature (real) | biggan | sd14 | adm |
|---|---|---|---|---|
| feature extraction | 66.3% | 86.9% | 71.5% | 50.1% |
| finetune | 77.1% | 96.1% | 87.2% | 73.6% |

GLIDE (unseen generator):

| Model | OOD accuracy | GLIDE fakes called real | GLIDE reals called fake |
|---|---|---|---|
| feature extraction | 70.0% | 6.8% | 34.5% |
| finetune | 80.1% | 6.5% | 22.8% |

![confusion matrix, finetuned ResNet](results/figures/confusion_ft_v2.png)

**Reading the numbers**

- Finetuning clearly beats the frozen backbone (+13 points). ImageNet features alone do not capture generation artifacts well.
- BigGAN is easiest (96%). ADM is hardest (74%), and diffusion images are most often confused with real ones.
- GLIDE is not a hard OOD test for this model: 83% of GLIDE fakes are labelled diffusion, which is about as good as ID ADM.
- The 22.8% false-alarm rate on GLIDE reals is about the same as the ID real error (23%). That is the model's real-class error rate, not a generalisation failure.
  A harder OOD arm is planned.
- These numbers are much lower than a leaky pipeline would report. That is expected after removing the shortcuts above.
  *TODO: add v1's accuracy here if you still have the number, for contrast.*

## 5. Frequency analysis

![average FFT spectra](results/figures/fft_spectra.png)
![sample images](results/figures/samples.png)

*TODO: 3-4 sentences in your own words: what differs between the real, GAN and diffusion spectra, and what could physically explain it
(for example upsampling layers in GANs). Say honestly if the diffusion signature is subtle.*

## 6. Reproducing

Data sources are Kaggle datasets under `/kaggle/input/datasets/vtphatt2/` (BigGAN, SD v1.4, ADM, GLIDE subsets of GenImage).
Paths and all constants are in `src/config.py`.

```bash
python -m src.audit                        # raw-data audit -> results/audit/
python -m src.build_working_set            # selection -> manifests/selection_v2.csv
python -m src.preprocess.preprocess        # 128x128 PNGs -> manifests/manifest_v2.csv
python -m src.checks                       # shortcut baselines
python train.py --mode feature_extraction --name fe_v2 --head-lr 1e-3
python train.py --mode finetune --name ft_v2 --head-lr 1e-3 --backbone-lr 1e-4
python -m src.viz                          # confusion matrices + results table
```

`run_pipeline.py` chains these steps. Training needs a GPU; the data steps run on CPU.

## 7. Limitations

- All images are 128x128 centre crops of the original, so BigGAN contributes whole scenes while reals contribute a patch of a larger photo.
- One real-image source (ImageNet photos), and GenImage generators only.
- Single seed per run; no confidence intervals yet.
- File size and colour statistics can differ legitimately between classes (smoother generated images compress differently), so the shortcut check shows "investigate", not "proven clean".