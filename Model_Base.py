import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.optim as optim


# Some parameters
CLASS_COUNT = 10
IMAGE_RES = 64
CNN_FILTERS = [8,16]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset and Training Config
EPOCHS = 10
TRANSFORM = transforms.Compose([
	transforms.Resize((IMAGE_RES, IMAGE_RES)),
	transforms.ToTensor()
])

TRAINSET = torchvision.datasets.CIFAR10(
	root="./CIFAR10/train",
	train=True,
	download=True,
	transform=TRANSFORM
)
TRAINING_LOADER = DataLoader(
	TRAINSET,
	batch_size=32,
	shuffle=True,
	num_workers=2
)
TESTSET = torchvision.datasets.CIFAR10(
	root="./CIFAR10/test",
	train=False,
	download=True,
	transform=TRANSFORM
)


class CNN(nn.Module):
	def __init__(self):
		super(CNN, self).__init__()
		self.net = nn.Sequential(
			nn.Conv2d(3, CNN_FILTERS[0], 3, stride=1, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2, stride=2),

			nn.Conv2d(CNN_FILTERS[0], CNN_FILTERS[1], 3, stride=1, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2, stride=2)
		)
	def forward(self, x):
		return self.net(x)

class Reconstructor(nn.Module):
	def __init__(self, encoder=None):
		super(Reconstructor, self).__init__()
		self.encoder = encoder if encoder is not None else CNN()
		self.decoder = nn.Sequential(
			nn.Upsample(scale_factor=2, mode="nearest"),
			nn.Conv2d(CNN_FILTERS[1], CNN_FILTERS[0], 3, stride=1, padding=1),
			nn.ReLU(),

			nn.Upsample(scale_factor=2, mode="nearest"),
			nn.Conv2d(CNN_FILTERS[0], 3, 3, stride=1, padding=1),
			nn.Sigmoid() # Sigmoid instead of ReLU to clamp value to SDR color range
		)

	def CNN(self,x): # For use in MLP
		return self.encoder(x)

	def forward(self,x): # For training
		x = self.encoder(x)
		x = self.decoder(x)
		return x

class MLP(nn.Module):
	def __init__(self, encoder = None): # cnnSource is cnn or Autoencoder source | autoencoding changes if model trains cnn source or uses frozen autoencoding weights
		super(MLP, self).__init__()

		self.encoder = encoder if encoder is not None else CNN()
		if encoder is not None: # If encoder is provided, assume it is already trained
			for param in self.encoder.parameters():
				param.requires_grad = False # Freezes encoder learnable parameters

		inpCount = (IMAGE_RES // 4) ** 2 * CNN_FILTERS[1]

		self.mlp = nn.Sequential(
			nn.Linear(inpCount, 512),
			nn.ReLU(),

			nn.Linear(512, 128),
			nn.ReLU(),

			nn.Linear(128, CLASS_COUNT)
		)

	def forward(self, x):
		x = self.encoder(x)
		x = torch.flatten(x, start_dim=1)
		x = self.mlp(x)
		return x

def displayImgs(*imgs):
	print("Image display not finished")


def main():
	parser = argparse.ArgumentParser(
		description="Autoencoder and CNN Neural Network Program for M27 IB Cohort Extended Essay"
	)
	parser.add_argument("--train", "-t", action="store_true", help="Train new network")
	parser.add_argument("--evaluate", "-e", action="store_true", help="Evaluate network accuracy against full test set. If flag isn't added, runs single image through network and displays result")
	parser.add_argument("--stage", "-s", type=str, help="Select which network type to train. Options are \"AE\", \"MLP\", or \"CNN\"", required=True)
	parser.add_argument("--ae", type=str, help="Select Autoencoder source")
	parser.add_argument("--mlp", type=str, help="Select Autoencoder's MLP Source")
	parser.add_argument("--cnn", type=str, help="Select CNN source")

	args = parser.parse_args()

	print(DEVICE)

	if args.stage == "AE":
		if args.train:
			# New autoencoder training

			ae = Reconstructor().to(DEVICE)

			criterion = nn.MSELoss()
			optimizer = optim.Adam(ae.parameters(), lr=.001)

			ae.train()

			for epoch in range(EPOCHS):
				for i, (imgs, _) in enumerate(TRAINING_LOADER):
					imgs = imgs.to(DEVICE)

					out = ae(imgs)
					loss = criterion(out, imgs) # compare output to original images

					optimizer.zero_grad()
					loss.backward()
					optimizer.step()

			torch.save(ae.state_dict(), "./CIFAR10/autoencoder.pth")

		else:
			if not args.ae:
				print("Must provide .pth source to run autoencoder")
				return
			ae = Reconstructor().to(DEVICE)
			ae.load_state_dict(torch.load(args.ae, map_location=DEVICE, weights_only=True))

			ae.eval()

			img, _ = next(iter(TRAINING_LOADER))

			out = ae(img[0].unsqueeze(0).to(DEVICE))

			#Display both images in a window
	elif args.stage == "MLP" or args.stage == "CNN" : # Full classifier, pretty much the same code for both autoencoded and not
		if args.train:
			ae = None
			if args.stage == "MLP":
				if not args.ae:
					print("Must provide autoencoder .pth source to train Autoencoded MLP")
					return

				ae = Reconstructor()
				ae.load_state_dict(torch.load(args.ae, map_location=DEVICE, weights_only=True))

			mlp = MLP(ae.encoder if ae else None).to(DEVICE)

			criterion = nn.CrossEntropyLoss()
			optimizer = optim.Adam(mlp.parameters(), lr=.001)

			mlp.train()

			for epoch in range(EPOCHS):
				for i, (imgs, lbls) in enumerate(TRAINING_LOADER):
					imgs = imgs.to(DEVICE)
					lbls = lbls.to(DEVICE)

					out = mlp(imgs)
					loss = criterion(out, lbls)

					optimizer.zero_grad()
					loss.backward()
					optimizer.step()

			torch.save(mlp.state_dict(), f"./CIFAR10/{"autoencoded_mlp" if ae else "CNN"}.pth")

		else:
			if not args.mlp and not args.cnn:
				print("Must provide .pth source to run Classifier")
				return

			mlp = MLP().to(DEVICE)
			mlp.load_state_dict(torch.load(args.mlp if args.mlp else args.cnn, map_location=DEVICE, weights_only=True))

			mlp.eval()

			img, _ = next(iter(TRAINING_LOADER))
			
			out = mlp(img[0].unsqueeze(0).to(DEVICE))
