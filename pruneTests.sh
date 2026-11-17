#!/bin/bash

for i in {1..5}; do
    echo "~~~~~~~~~~~~~~~ Testing MLP $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s MLP --mlp "./CIFAR10/$i/autoencoded_mlp_$i.pth" -p 10

    echo "~~~~~~~~~~~~~~~ Testing CNN $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s CNN --cnn "./CIFAR10/$i/cnn_$i.pth" -p 10

    mv ./CIFAR10/*.csv "./CIFAR10/$i/"
    
    # Append _$i to the newly moved pruning CSVs
    for f in "./CIFAR10/$i/"*_pruning.csv; do
        [ -e "$f" ] || continue
        mv "$f" "${f%.csv}_$i.csv"
    done
done