@echo off

:: Generate 5 new models to test against
for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Training Autoencoder ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s AE -t
	echo ~~~~~~~~~~~~~~~ Training MLP ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s MLP --ae ./MNIST/autoencoder.pth -t
	echo ~~~~~~~~~~~~~~~ Traning CNN ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s CNN -t

	echo ~~~~~~~~~~~~~~~ Testing MLP ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s MLP --mlp ./MNIST/autoencoded_mlp.pth -e
	echo ~~~~~~~~~~~~~~~ Testing CNN ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s CNN --cnn ./MNIST/cnn.pth -e

	echo ~~~~~~~~~~~~~~~ Moving Contents ~~~~~~~~~~~~~~~
	mkdir .\MNIST\%%i\
	move .\MNIST\*.pth .\MNIST\%%i\
	move .\MNIST\*.csv .\MNIST\%%i\
)