import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn.utils.prune as prune
import matplotlib.pyplot as plt
import numpy as np
import warnings
import math

warnings.filterwarnings("ignore", message=".*align should be passed as Python or NumPy boolean.*")


# Some parameters
CLASS_COUNT = 10
IMAGE_RES = 64
CNN_FILTERS = [8,16]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Dataset and Training Config
EPOCHS = 10
UNLOCK_AFTER = .5 # Unlock CNN after x percent of epochs ran
BATCH_INTERVAL = 30 # how often to log loss while training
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
TESTING_LOADER = DataLoader(
	TESTSET,
	batch_size=32,
	shuffle=False,
	num_workers=2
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
				param.requires_grad = False # Freezes encoder learnable parameters by disabling gradient calculations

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

def displayImgs(title, *imgs):
	fig, axes = plt.subplots(1, len(imgs), figsize=(4 * len(imgs), 4))
	fig.suptitle(title, fontsize=16)

	if len(imgs) == 1:
		axes = [axes]

	titles = ["Image Input", "Reconstructed Output"] # Second image only used for autoencoder, single image input will only have Image Input subtitle

	for i, (ax, img) in enumerate(zip(axes, imgs)):
		imgNP = img.detach().cpu().numpy() # Transform into a usable image

		imgNP = imgNP.transpose(1, 2, 0)

		ax.imshow(imgNP)
		if i < len(titles):
			ax.set_title(titles[i])
		ax.axis('off')

	plt.tight_layout()
	plt.show()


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
	parser.add_argument("--prune","-p", type=int, help="How many datapoints to collect between 0-100%% pruning. Leave blank to not prune")

	args = parser.parse_args()

	print("Cuda Available: ",torch.cuda.is_available())

	if args.stage == "AE":
		if args.train:
			# New autoencoder training

			ae = Reconstructor().to(DEVICE)

			criterion = nn.MSELoss()
			optimizer = optim.Adam(ae.parameters(), lr=.001)

			ae.train()

			lossOverTime = []

			for epoch in range(EPOCHS):
				print(f"\nEpoch: {epoch}\n")
				runningLoss = 0
				for i, (imgs, _) in enumerate(TRAINING_LOADER):
					imgs = imgs.to(DEVICE)

					out = ae(imgs)
					loss = criterion(out, imgs) # compare output to original images

					optimizer.zero_grad()
					loss.backward()
					optimizer.step()
					runningLoss+= loss.item()

					if i > 0 and i % BATCH_INTERVAL == 0:
						lossOverTime.append(runningLoss/BATCH_INTERVAL) # Divide by batch interval to get average loss
						runningLoss = 0

			torch.save(ae.state_dict(), "./CIFAR10/autoencoder.pth")

			with open(f"./CIFAR10/autoencoder_train.csv", "w") as file:
				file.write(f"Batch #,Loss\n")
				for i in range(len(lossOverTime)):
					file.write(f"{BATCH_INTERVAL*i},{lossOverTime[i]}\n")


		else:
			if not args.ae:
				print("Must provide .pth source to run autoencoder")
				return
			ae = Reconstructor().to(DEVICE)
			ae.load_state_dict(torch.load(args.ae, map_location=DEVICE, weights_only=True))

			ae.eval()

			with torch.no_grad():  # Gradient calculations are slow
				if args.evaluate:
					criterion = nn.MSELoss()

					runningLoss = 0
					for i, (imgs, lbl) in enumerate(TESTING_LOADER):
						imgs = imgs.to(DEVICE)

						out = ae(imgs)

						loss = criterion(imgs,out).item()
						runningLoss+= loss

					with open(f"./CIFAR10/autoencoder_test.csv", "w") as file:
						file.write(F"Average Loss:,{runningLoss / len(TESTING_LOADER)}")
				else:
					imgBatch, _ = next(iter(TRAINING_LOADER))
					
					img = imgBatch[0].unsqueeze(0).to(DEVICE)
					
					out = ae(img)

					displayImgs("Autoencoder Reconstruction", img.squeeze(0), out.squeeze(0)) # Display both images in a window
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

			lossOverTime = []
			epochAccuracy = []

			for epoch in range(EPOCHS):
				runningLoss = 0
				print(f"\nEpoch: {epoch}\n")

				if epoch == math.floor(EPOCHS * UNLOCK_AFTER) and args.stage == "MLP": # At the set unlock time, unlock the pretrained mlp
					for param in mlp.encoder.parameters():
						param.requires_grad = True # Unfreeze weights to start full network training

					# Drop the learning rate for fine tuning weights
					for param_group in optimizer.param_groups:
						param_group['lr'] = 0.0001


				for i, (imgs, lbls) in enumerate(TRAINING_LOADER):
					imgs = imgs.to(DEVICE)
					lbls = lbls.to(DEVICE)

					out = mlp(imgs)
					loss = criterion(out, lbls)

					optimizer.zero_grad()
					loss.backward()
					optimizer.step()
					runningLoss+= loss.item()

					if i > 0 and i % BATCH_INTERVAL == 0:
						lossOverTime.append(runningLoss/BATCH_INTERVAL)
						runningLoss = 0

				# Test accuracy against test set
				# print("\nCalculating Epoch Accuracy\n")
				mlp.eval()
				correct = 0
				total = 0
				with torch.no_grad():
					for i, (imgs, lbls) in enumerate(TESTING_LOADER):
						imgs = imgs.to(DEVICE)
						lbls = lbls.to(DEVICE)

						out = mlp(imgs)
						_, index = torch.max(out, 1) # _ is max value, index is index of math value

						total+= imgs.size(0)
						correct+= (index == lbls).sum().item()

				epochAccuracy.append(correct/total)
				mlp.train() # Switch back to training for next epoch cycle

			torch.save(mlp.state_dict(), f"./CIFAR10/{"autoencoded_mlp" if ae else "cnn"}.pth")

			with open(f"./CIFAR10/{"autoencoded_mlp" if args.stage == "MLP" else "cnn"}_train.csv", "w") as file:
				file.write(f"Batch #,Loss,Epoch #,Accuracy\n")
				for i in range(max(len(lossOverTime), len(epochAccuracy))):
					file.write(f"{BATCH_INTERVAL*i},{lossOverTime[i] if i < len(lossOverTime) else ""},{i},{epochAccuracy[i] if i < len(epochAccuracy) else ""}\n")

		else:
			if not args.mlp and not args.cnn:
				print("Must provide .pth source to run Classifier")
				return

			mlp = MLP().to(DEVICE)
			mlp.load_state_dict(torch.load(args.mlp if args.mlp else args.cnn, map_location=DEVICE, weights_only=True))

			mlp.eval()

			with torch.no_grad(): # Gradient calculations are slow
				if args.prune:
					pruneInt = 1.0/args.prune

					totals = [] # Will be the same for each run, but I'm to lazy to look up dataset size method, this works fine
					corrects = []
					for pr in range(args.prune):
						print(f"Testing Prune Level: {pr}")
						
						total = 0
						correct = 0

						prune.l1_unstructured(mlp.mlp[0], "weight", pruneInt * pr) # First layer
						prune.l1_unstructured(mlp.mlp[2], "weight", pruneInt * pr) # Second layer

						for i, (imgs, lbls) in enumerate(TESTING_LOADER):
							imgs = imgs.to(DEVICE)
							lbls = lbls.to(DEVICE)

							out = mlp(imgs)
							_, index = torch.max(out, 1) # _ is max value, index is index of math value

							total+= imgs.size(0)
							correct+= (index == lbls).sum().item()

						totals.append(total)
						corrects.append(correct)

					
					with open(f"./CIFAR10/{"autoencoded_mlp" if args.stage == "MLP" else "cnn"}_pruning.csv", "w") as file:
						file.write("Prune Amount,Accuracy\n")
						file.write("\n".join(f"{i * pruneInt},{corrects[i]/totals[i]}" for i in range(len(corrects))))
					

				elif args.evaluate:
					lblList = []
					predictList = []

					for i, (imgs, lbls) in enumerate(TESTING_LOADER):
						imgs = imgs.to(DEVICE)
						lbls = lbls.to(DEVICE)

						out = mlp(imgs)

						lblsArr = lbls.detach().cpu().tolist() # Should be 1d array of [batch size] length
						outArr = out.detach().cpu().tolist() # Should be 2d array of [batch size] by [Class Count]

						for l in lblsArr: lblList.append(l)
						for o in outArr: predictList.append(o)

					lblNp = np.array(lblList)
					predictNp = np.array(predictList)

					print(lblNp.shape)
					print(predictNp.shape)

					with open(f"./CIFAR10/{"autoencoded_mlp" if args.stage == "MLP" else "cnn"}_test.csv", "w") as file:
						file.write("Correct Label:,Values...\n")
						for i in range(lblNp.shape[0]):
							prdctStr = ",".join(str(o) for o in predictNp[i])
							file.write(f"{lblNp[i]},{prdctStr}\n")
						
				else:
					imgBatch, lblBatch = next(iter(TRAINING_LOADER)) # Training loader is randomized, doesn't matter for single demo run because there isn't any analysis

					img = imgBatch[0].unsqueeze(0).to(DEVICE)
					lbl = lblBatch[0].item()
					
					out = mlp(img).detach().cpu().numpy()[0]

					print(f"Correct Label: {TRAINSET.classes[lbl]}")
					print("\n".join(f"{TRAINSET.classes[i]}: {out[i]}" for i in range(out.size)))
					print(f"Parameter Count: {sum(p.numel() for p in mlp.parameters())}")

					displayImgs("Classifier Input",img.squeeze(0))


if __name__ == '__main__':
    main()