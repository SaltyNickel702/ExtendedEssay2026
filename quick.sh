i=1
echo "~~~~~~~~~~~~~~~ Moving and Renaming Contents $i ~~~~~~~~~~~~~~~"
# mkdir -p "./CIFAR10/$i/"
# mv ./CIFAR10/*.pth "./CIFAR10/$i/"
# mv ./CIFAR10/*.csv "./CIFAR10/$i/"

# Loop through the new folder and append _$i to the end of the filenames
for f in "./CIFAR10/$i/"*.pth; do
	[ -e "$f" ] || continue # Prevents errors if no .pth files are found
	mv "$f" "${f%.pth}_$i.pth"
done

for f in "./CIFAR10/$i/"*.csv; do
	[ -e "$f" ] || continue # Prevents errors if no .csv files are found
	mv "$f" "${f%.csv}_$i.csv"
done