@echo off

for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Testing MLP ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s MLP --mlp .\CIFAR10\%%i\autoencoded_mlp.pth -p 10
	echo ~~~~~~~~~~~~~~~ Testing CNN ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s CNN --cnn .\CIFAR10\%%i\cnn.pth -p 10


	move .\CIFAR10\*.csv .\CIFAR10\%%i\
)