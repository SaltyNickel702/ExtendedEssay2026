# My python stopped working in command prompt for some reason, so I'm working out of bash now

# Generate 5 new models to test against
for i in {1..5}; do
    echo "~~~~~~~~~~~~~~~ Training Autoencoder $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s AE -t
    
    echo "~~~~~~~~~~~~~~~ Training MLP $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s MLP --ae ./CIFAR10/autoencoder.pth -t
    
    echo "~~~~~~~~~~~~~~~ Training CNN $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s CNN -t

    echo "~~~~~~~~~~~~~~~ Testing MLP $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s MLP --mlp ./CIFAR10/autoencoded_mlp.pth -e
    
    echo "~~~~~~~~~~~~~~~ Testing CNN $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s CNN --cnn ./CIFAR10/cnn.pth -e

    echo "~~~~~~~~~~~~~~~ Moving and Renaming Contents $i ~~~~~~~~~~~~~~~"
    mkdir -p "./CIFAR10/$i/"
    mv ./CIFAR10/*.pth "./CIFAR10/$i/"
    mv ./CIFAR10/*.csv "./CIFAR10/$i/"

    # Loop through the new folder and append _$i to the end of the filenames
    for f in "./CIFAR10/$i/"*.pth; do
        [ -e "$f" ] || continue # Prevents errors if no .pth files are found
        mv "$f" "${f\%.pth}_$i.pth"
    done

    for f in "./CIFAR10/$i/"*.csv; do
        [ -e "$f" ] || continue # Prevents errors if no .csv files are found
        mv "$f" "${f\%.csv}_$i.csv"
    done
done