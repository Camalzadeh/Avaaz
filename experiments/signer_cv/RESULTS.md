# Results: estimated signers and signer-grouped CV

Validation data only; the test split is never loaded. Generated with `analysis/tables.py analysis/analysis.json`
(matched tables) and `cv/summarize_cv.py` (all-samples table). Method and caveats: [README.md](README.md).

**In short.** Holding out the estimated signers costs every model at most about two points. On the same samples
the hand-crop ResNet18 and the landmark Transformer are level; the landmark sequence models make no errors inside
the four motion pairs, the two ResNet18 models do. Because one person often spans several estimated groups, every drop
below is a lower bound.

## Validation split, matched samples (1896 samples with landmarks, 3 seeds)

| Model | macro-F1 | accuracy | static F1 | dynamic F1 | motion-pair errors per seed | macro-F1 on all samples |
|---|---|---|---|---|---|---|
| Transformer (landmarks) | 0.951 ± 0.003 | 0.954 ± 0.002 | 0.954 | 0.944 | 0, 0, 0 | 0.951 (n=1896) |
| ResNet18, hand crop | 0.952 ± 0.002 | 0.955 ± 0.003 | 0.968 | 0.922 | 11, 7, 7 | 0.934 (n=2024) |
| GRU on fine-tuned crop features | 0.962 ± 0.004 | 0.964 ± 0.004 | 0.969 | 0.942 | 1, 0, 0 | 0.947 (n=2024) |
| Average of fine-tuned crop features | 0.956 ± 0.005 | 0.959 ± 0.004 | 0.971 | 0.932 | 9, 7, 3 | 0.936 (n=2024) |
| GRU + velocity | 0.927 ± 0.001 | 0.929 ± 0.001 | 0.923 | 0.938 | 0, 0, 0 | 0.927 (n=1896) |
| GRU, gaps > 10 frames left empty | 0.927 ± 0.004 | 0.929 ± 0.004 | 0.924 | 0.935 | 0, 0, 0 | 0.927 (n=1896) |
| Per-frame MLP (landmarks) | 0.891 ± 0.001 | 0.898 ± 0.002 | 0.931 | 0.867 | 63, 68, 65 | 0.891 (n=1896) |
| GRU on frozen ImageNet features | 0.671 ± 0.016 | 0.682 ± 0.015 | 0.666 | 0.687 | 0, 0, 1 | 0.656 (n=2024) |
| Average of frozen ImageNet features | 0.644 ± 0.006 | 0.659 ± 0.007 | 0.673 | 0.615 | 9, 9, 8 | 0.627 (n=2024) |

## 5-fold CV, matched samples (the samples every model of the fold could score)

| Model | rnd macro-F1 | grp macro-F1 | drop | motion-pair errors rnd / grp |
|---|---|---|---|---|
| GRU (landmarks) | 0.930 ± 0.006 | 0.922 ± 0.003 | 0.009 | 0 / 0 |
| Transformer (landmarks) | 0.946 ± 0.004 | 0.941 ± 0.002 | 0.004 | 0 / 0 |
| ResNet18, hand crop | 0.953 ± 0.005 | 0.943 ± 0.013 | 0.011 | 26 / 48 |
| ResNet18, full frame | 0.879 ± 0.015 | 0.857 ± 0.019 | 0.021 | 332 / 360 |

| Transformer − hand crop, per fold | rnd | grp |
|---|---|---|
| mean ± std | -0.007 ± 0.004 | -0.001 ± 0.013 |
| folds | -0.006, -0.002, -0.010, -0.013, -0.006 | -0.009, +0.008, -0.004, -0.016, +0.017 |

## Seen vs unseen signers on the original validation split

Of the 2,024 original validation samples, 86 % come from a signer id that also occurs in training and 95 % from a
seen signer group. On the 1,896 samples with landmarks (233 of them from unseen signer ids), accuracy gap
seen − unseen, with a 95 % signer-level bootstrap interval (2,000 resamples, `analysis/boot_matched.py`):

| Model | Gap | 95 % interval |
|---|---|---|
| Transformer (landmarks) | 0.027 | [−0.004, 0.060] |
| ResNet18, hand crop | 0.020 | [−0.008, 0.052] |
| GRU on fine-tuned crop features | 0.014 | [−0.013, 0.045] |
| Average of fine-tuned crop features | 0.020 | [−0.009, 0.049] |

None of the gaps is significant with 233 unseen samples.

## 5-fold CV, all samples each model could score

Kept for reference: the image models score more samples here (about 2,293 per fold) than the landmark models
(about 2,167), so the two groups are not directly comparable in this table.

| Model | Protocol | macro-F1 | accuracy | static F1 | dynamic F1 | train acc | motion-pair errors (sum over folds) |
|---|---|---|---|---|---|---|---|
| GRU (landmarks) | rnd | 0.930 ± 0.006 (n=5) | 0.931 ± 0.006 (n=5) | 0.925 ± 0.006 (n=5) | 0.945 ± 0.017 (n=5) | 0.951 ± 0.002 (n=5) | 0 |
| GRU (landmarks) | grp | 0.922 ± 0.003 (n=5) | 0.923 ± 0.004 (n=5) | 0.917 ± 0.004 (n=5) | 0.935 ± 0.007 (n=5) | 0.947 ± 0.003 (n=5) | 0 |
| Transformer (landmarks) | rnd | 0.946 ± 0.004 (n=5) | 0.946 ± 0.004 (n=5) | 0.944 ± 0.006 (n=5) | 0.951 ± 0.008 (n=5) | 0.969 ± 0.005 (n=5) | 0 |
| Transformer (landmarks) | grp | 0.941 ± 0.002 (n=5) | 0.943 ± 0.003 (n=5) | 0.940 ± 0.005 (n=5) | 0.946 ± 0.011 (n=5) | 0.971 ± 0.004 (n=5) | 0 |
| ResNet18, hand crop | rnd | 0.941 ± 0.005 (n=5) | 0.943 ± 0.004 (n=5) | 0.957 ± 0.005 (n=5) | 0.919 ± 0.011 (n=5) | 0.998 ± 0.001 (n=5) | 37 |
| ResNet18, hand crop | grp | 0.928 ± 0.015 (n=5) | 0.931 ± 0.014 (n=5) | 0.948 ± 0.011 (n=5) | 0.910 ± 0.024 (n=5) | 0.995 ± 0.005 (n=5) | 61 |
| ResNet18, full frame | rnd | 0.874 ± 0.014 (n=5) | 0.887 ± 0.010 (n=5) | 0.935 ± 0.005 (n=5) | 0.770 ± 0.042 (n=5) | 0.961 ± 0.015 (n=5) | 336 |
| ResNet18, full frame | grp | 0.852 ± 0.020 (n=5) | 0.864 ± 0.018 (n=5) | 0.915 ± 0.015 (n=5) | 0.753 ± 0.042 (n=5) | 0.970 ± 0.009 (n=5) | 365 |

## Drop from rnd to grp (paired by fold index)

| Model | macro-F1 drop | per fold | accuracy drop |
|---|---|---|---|
| GRU (landmarks) | 0.009 | 0.012, -0.000, 0.016, 0.005, 0.011 | 0.008 |
| Transformer (landmarks) | 0.004 | 0.011, 0.001, 0.004, 0.002, 0.003 | 0.004 |
| ResNet18, hand crop | 0.013 | 0.006, 0.007, 0.025, -0.001, 0.028 | 0.012 |
| ResNet18, full frame | 0.022 | 0.012, 0.035, 0.043, 0.002, 0.020 | 0.023 |
