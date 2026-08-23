@echo off

:: Generate 5 new models to test against
for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Training Autoencoder %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s AE -t
	
	echo ~~~~~~~~~~~~~~~ Training MLP %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s MLP --ae ./CIFAR10/autoencoder.pth -t
	
	echo ~~~~~~~~~~~~~~~ Training CNN %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s CNN -t

	echo ~~~~~~~~~~~~~~~ Testing MLP %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s MLP --mlp ./CIFAR10/autoencoded_mlp.pth -e
	
	echo ~~~~~~~~~~~~~~~ Testing CNN %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s CNN --cnn ./CIFAR10/cnn.pth -e

	echo ~~~~~~~~~~~~~~~ Moving and Renaming Contents %%i ~~~~~~~~~~~~~~~
	mkdir .\CIFAR10\%%i\
	move .\CIFAR10\*.pth .\CIFAR10\%%i\
	move .\CIFAR10\*.csv .\CIFAR10\%%i\

	:: Loop through the new folder and append _%%i to the end of the filenames
	for %%f in (.\CIFAR10\%%i\*.pth) do ren "%%f" "%%~nf_%%i%%~xf"
	for %%f in (.\CIFAR10\%%i\*.csv) do ren "%%f" "%%~nf_%%i%%~xf"
)