@echo off

:: Generate 5 new models to test against
for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Training Autoencoder ~~~~~~~~~~~~~~~
	python3 Model_Base.py -s AE -t
	echo ~~~~~~~~~~~~~~~ Training MLP ~~~~~~~~~~~~~~~
	python3 Model_Base.py -s MLP --ae ./CIFAR10/autoencoder.pth -t
	echo ~~~~~~~~~~~~~~~ Traning CNN ~~~~~~~~~~~~~~~
	python3 Model_Base.py -s CNN -t

	echo ~~~~~~~~~~~~~~~ Testing MLP ~~~~~~~~~~~~~~~
	python3 Model_Base.py -s MLP --mlp ./CIFAR10/autoencoded_mlp.pth -e
	echo ~~~~~~~~~~~~~~~ Testing CNN ~~~~~~~~~~~~~~~
	python3 Model_Base.py -s CNN --cnn ./CIFAR10/cnn.pth -e

	echo ~~~~~~~~~~~~~~~ Moving Contents ~~~~~~~~~~~~~~~
	mkdir .\CIFAR10\%%i\
	move .\CIFAR10\*.pth .\CIFAR10\%%i\
	move .\CIFAR10\*.csv .\CIFAR10\%%i\
)