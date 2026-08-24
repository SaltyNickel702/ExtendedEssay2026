@echo off

for /L %%i in (1,1,5) do (
	echo ~~~~~~~~~~~~~~~ Testing Autencoder %%i ~~~~~~~~~~~~~~~
	python3 Model_CIFAR10.py -s AE --ae .\CIFAR10\%%i\autoencoder_%%i.pth -e

	ren .\CIFAR10\autoencoder_test.csv autoencoder_test_%%i.csv
	move .\CIFAR10\autoencoder_test_%%i.csv .\CIFAR10\%%i\
)