# My python stopped working in command prompt for some reason, so I'm working out of bash now

for i in {1..5}; do
    echo "~~~~~~~~~~~~~~~ Testing Autoencoder $i ~~~~~~~~~~~~~~~"
    python3 Model_CIFAR10.py -s AE --ae "./CIFAR10/$i/autoencoder_$i.pth" -e

    # In Bash, 'mv' handles both renaming and moving at the same time
    mv ./CIFAR10/autoencoder_test.csv "./CIFAR10/$i/autoencoder_test_$i.csv"
done