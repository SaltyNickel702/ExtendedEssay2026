@echo off

for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Testing MLP ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s MLP --mlp .\MNIST\%%i\autoencoded_mlp.pth -p 10
	echo ~~~~~~~~~~~~~~~ Testing CNN ~~~~~~~~~~~~~~~
	python3 Model_MNIST.py -s CNN --cnn .\MNIST\%%i\cnn.pth -p 10


	move .\MNIST\*.csv .\MNIST\%%i\
)