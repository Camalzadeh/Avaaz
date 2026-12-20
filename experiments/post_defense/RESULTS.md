# Avaaz: müdafiədən sonrakı təcrübələr (yalnız validation)

Bütün rəqəmlər Kaggle validation hissəsindədir (2 024 nümunə, ResNet18 üçün hamısı; skelet modelləri üçün əli tapılanlar). Test hissəsinə toxunulmayıb.

## Köhnə baseline-lar (paperdəki run-lar)

| Təcrübə | seed | val macro-F1 | statik F1 | dinamik F1 | ECE | train acc | best epoch |
|---|---|---|---|---|---|---|---|
| landmark_gru | 3 | 0.929 ± 0.002 | 0.926 ± 0.003 | 0.941 ± 0.004 | 0.148 ± 0.004 | – | 52 ± 9 |
| landmark_gru_big | 3 | 0.942 ± 0.004 | 0.942 ± 0.004 | 0.939 ± 0.004 | 0.108 ± 0.003 | – | 39 ± 11 |
| landmark_gru_no_ls | 3 | 0.934 ± 0.001 | 0.931 ± 0.002 | 0.943 ± 0.003 | 0.020 ± 0.002 | – | 56 ± 3 |
| rgb_resnet18_kaggle | 3 | 0.896 ± 0.006 | 0.945 ± 0.002 | 0.812 ± 0.020 | 0.089 ± 0.004 | – | 19 ± 6 |

## Yeni təcrübələr

| Təcrübə | seed | val macro-F1 | statik F1 | dinamik F1 | ECE | train acc | best epoch |
|---|---|---|---|---|---|---|---|
| gru_maxgap0 | 3 | 0.927 ± 0.002 | 0.925 ± 0.003 | 0.932 ± 0.005 | 0.144 ± 0.003 | 0.950 ± 0.003 | 52 ± 7 |
| gru_maxgap5 | 2 | 0.930 ± 0.001 | 0.926 ± 0.000 | 0.943 ± 0.003 | 0.152 ± 0.003 | 0.949 ± 0.003 | 46 ± 6 |
| gru_static_mix | 2 | 0.904 ± 0.003 | 0.904 ± 0.005 | 0.920 ± 0.002 | 0.191 ± 0.006 | 0.925 ± 0.004 | 48 ± 11 |
| gru_static_repeat | 3 | 0.573 ± 0.011 | 0.521 ± 0.031 | 0.824 ± 0.029 | 0.398 ± 0.027 | 0.589 ± 0.026 | 6 ± 1 |

## Uzunluq qısayolu: statik şəkli N dəfə təkrarlamaq (val statik nümunələr)

| Run | N=1 acc | N=8 | N=16 | N=32 | N=64 | N=64-də dinamik hərf deyir |
|---|---|---|---|---|---|---|
| gru_static_mix_s0 | 0.913 | 0.926 | 0.919 | 0.905 | 0.881 | 0.066 |
| gru_static_mix_s1 | 0.903 | 0.928 | 0.926 | 0.923 | 0.924 | 0.014 |

## Dinamik hərflər: sıranı pozmaq (val video nümunələr)

| Run | tam | orta kadr | tərsinə | qarışdırılmış |
|---|---|---|---|---|
| gru_static_mix_s0 | 0.898 | 0.000 | 0.529 | 0.762 |
| gru_static_mix_s1 | 0.901 | 0.000 | 0.484 | 0.714 |

## Kalibrasiya: temperature scaling (val-ın yarısında T tap, o biri yarısında yoxla)

| Run | acc | orta əminlik | ECE əvvəl | T | ECE sonra (2-fold) | orta əminlik sonra |
|---|---|---|---|---|---|---|
| gru_static_mix_s0 | 0.910 | 0.725 | 0.185 | 0.59 | 0.023 | 0.894 |
| gru_static_mix_s1 | 0.903 | 0.707 | 0.196 | 0.58 | 0.022 | 0.882 |
