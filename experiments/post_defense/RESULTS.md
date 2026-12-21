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

## Overfitting yoxlaması: köhnə run-lar, train vs val (augmentation-sız, eval rejimi)

| Run | train acc | val acc | train F1 | val F1 | train CE | val CE |
|---|---|---|---|---|---|---|
| landmark_gru_big_no_ls_s0 | 0.971 | 0.940 | 0.972 | 0.938 | 0.096 | 0.245 |
| landmark_gru_big_no_ls_s1 | 0.966 | 0.940 | 0.967 | 0.937 | 0.105 | 0.266 |
| landmark_gru_big_no_ls_s2 | 0.967 | 0.941 | 0.968 | 0.940 | 0.099 | 0.256 |
| landmark_gru_big_s0 | 0.953 | 0.938 | 0.953 | 0.936 | 0.263 | 0.332 |
| landmark_gru_big_s1 | 0.972 | 0.947 | 0.973 | 0.945 | 0.210 | 0.300 |
| landmark_gru_big_s2 | 0.973 | 0.946 | 0.974 | 0.944 | 0.213 | 0.308 |
| landmark_gru_no_ls_s0 | 0.958 | 0.937 | 0.960 | 0.935 | 0.168 | 0.281 |
| landmark_gru_no_ls_s1 | 0.958 | 0.936 | 0.960 | 0.934 | 0.166 | 0.286 |
| landmark_gru_no_ls_s2 | 0.958 | 0.934 | 0.960 | 0.932 | 0.159 | 0.285 |
| landmark_gru_s0 | 0.952 | 0.934 | 0.954 | 0.932 | 0.321 | 0.401 |
| landmark_gru_s1 | 0.945 | 0.930 | 0.946 | 0.928 | 0.350 | 0.417 |
| landmark_gru_s2 | 0.953 | 0.930 | 0.955 | 0.929 | 0.323 | 0.400 |

## Uzunluq qısayolu: statik şəkli N dəfə təkrarlamaq (val statik nümunələr)

| Run | N=1 acc | N=8 | N=16 | N=32 | N=64 | N=64-də dinamik hərf deyir |
|---|---|---|---|---|---|---|
| gru_static_mix_s0 | 0.913 | 0.926 | 0.919 | 0.905 | 0.881 | 0.066 |
| gru_static_mix_s1 | 0.903 | 0.928 | 0.926 | 0.923 | 0.924 | 0.014 |
| landmark_gru_big_no_ls_s0 | 0.943 | 0.170 | 0.087 | 0.058 | 0.037 | 0.911 |
| landmark_gru_big_no_ls_s1 | 0.942 | 0.162 | 0.078 | 0.045 | 0.028 | 0.940 |
| landmark_gru_big_no_ls_s2 | 0.943 | 0.135 | 0.072 | 0.043 | 0.032 | 0.928 |
| landmark_gru_big_s0 | 0.938 | 0.158 | 0.047 | 0.022 | 0.012 | 0.968 |
| landmark_gru_big_s1 | 0.949 | 0.250 | 0.070 | 0.018 | 0.011 | 0.986 |
| landmark_gru_big_s2 | 0.947 | 0.275 | 0.102 | 0.036 | 0.017 | 0.963 |
| landmark_gru_no_ls_s0 | 0.935 | 0.267 | 0.107 | 0.078 | 0.068 | 0.928 |
| landmark_gru_no_ls_s1 | 0.935 | 0.152 | 0.049 | 0.029 | 0.022 | 0.974 |
| landmark_gru_no_ls_s2 | 0.931 | 0.197 | 0.074 | 0.053 | 0.045 | 0.942 |
| landmark_gru_s0 | 0.932 | 0.149 | 0.049 | 0.028 | 0.025 | 0.972 |
| landmark_gru_s1 | 0.928 | 0.240 | 0.045 | 0.017 | 0.011 | 0.988 |
| landmark_gru_s2 | 0.926 | 0.182 | 0.090 | 0.056 | 0.041 | 0.949 |

## Dinamik hərflər: sıranı pozmaq (val video nümunələr)

| Run | tam | orta kadr | tərsinə | qarışdırılmış |
|---|---|---|---|---|
| gru_static_mix_s0 | 0.898 | 0.000 | 0.529 | 0.762 |
| gru_static_mix_s1 | 0.901 | 0.000 | 0.484 | 0.714 |
| landmark_gru_big_no_ls_s0 | 0.928 | 0.000 | 0.874 | 0.893 |
| landmark_gru_big_no_ls_s1 | 0.930 | 0.000 | 0.810 | 0.898 |
| landmark_gru_big_no_ls_s2 | 0.933 | 0.000 | 0.872 | 0.912 |
| landmark_gru_big_s0 | 0.936 | 0.000 | 0.840 | 0.872 |
| landmark_gru_big_s1 | 0.941 | 0.000 | 0.885 | 0.893 |
| landmark_gru_big_s2 | 0.944 | 0.000 | 0.856 | 0.904 |
| landmark_gru_no_ls_s0 | 0.947 | 0.000 | 0.813 | 0.901 |
| landmark_gru_no_ls_s1 | 0.939 | 0.000 | 0.834 | 0.888 |
| landmark_gru_no_ls_s2 | 0.944 | 0.000 | 0.882 | 0.890 |
| landmark_gru_s0 | 0.941 | 0.000 | 0.848 | 0.874 |
| landmark_gru_s1 | 0.936 | 0.000 | 0.853 | 0.880 |
| landmark_gru_s2 | 0.947 | 0.000 | 0.845 | 0.877 |

## Kalibrasiya: temperature scaling (val-ın yarısında T tap, o biri yarısında yoxla)

| Run | acc | orta əminlik | ECE əvvəl | T | ECE sonra (2-fold) | orta əminlik sonra |
|---|---|---|---|---|---|---|
| gru_static_mix_s0 | 0.910 | 0.725 | 0.185 | 0.59 | 0.023 | 0.894 |
| gru_static_mix_s1 | 0.903 | 0.707 | 0.196 | 0.58 | 0.022 | 0.882 |
| landmark_gru_big_no_ls_s0 | 0.940 | 0.946 | 0.016 | 1.19 | 0.020 | 0.929 |
| landmark_gru_big_no_ls_s1 | 0.940 | 0.947 | 0.014 | 1.24 | 0.022 | 0.925 |
| landmark_gru_big_no_ls_s2 | 0.941 | 0.947 | 0.010 | 1.23 | 0.017 | 0.927 |
| landmark_gru_big_s0 | 0.938 | 0.828 | 0.111 | 0.68 | 0.017 | 0.937 |
| landmark_gru_big_s1 | 0.947 | 0.844 | 0.103 | 0.68 | 0.012 | 0.945 |
| landmark_gru_big_s2 | 0.946 | 0.839 | 0.108 | 0.68 | 0.007 | 0.948 |
| landmark_gru_no_ls_s0 | 0.937 | 0.918 | 0.023 | 1.03 | 0.026 | 0.914 |
| landmark_gru_no_ls_s1 | 0.936 | 0.918 | 0.019 | 1.04 | 0.024 | 0.913 |
| landmark_gru_no_ls_s2 | 0.934 | 0.917 | 0.019 | 1.04 | 0.026 | 0.912 |
| landmark_gru_s0 | 0.934 | 0.787 | 0.147 | 0.64 | 0.018 | 0.919 |
| landmark_gru_s1 | 0.930 | 0.777 | 0.153 | 0.63 | 0.022 | 0.914 |
| landmark_gru_s2 | 0.930 | 0.786 | 0.144 | 0.64 | 0.017 | 0.921 |
