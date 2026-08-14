import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms


IMG_RESOLUTION = 64 #Square Image
CNN_FINAL_DEPTH = 8
CLASS_COUNT = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Autoencoder(nn.Module):
	def __init__(self):
		super(Autoencoder, self).__init__()
		self.dimRedn = nn.Sequential(
			#Two convolutions with 2x2 pooling and relu after each
			nn.Conv2d(3, 16, 3, stride=1, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2, stride=2),
			nn.Conv2d(16, CNN_FINAL_DEPTH, 3, stride=1, padding=1),
			nn.ReLU(),
			nn.MaxPool2d(2, stride=2)
		)
		self.decoder = nn.Sequential(
			nn.ConvTranspose2d(CNN_FINAL_DEPTH, 16, 3, stride=2,
                               padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 3, stride=2,
                               padding=1, output_padding=1),
            nn.Sigmoid()
		)
	def encode(self,x):
		return self.dimRedn(x)

	def forward(self, x):
		latent = self.dimRedn(x)
		reconstructed = self.decoder(latent)
		return reconstructed
	
class MLP(nn.Module):
	def __init__(self,ae_source):
		# Two fully connected layers
		inpCount = (IMG_RESOLUTION // 4) ** 2 * CNN_FINAL_DEPTH # Total Values present in the CNN
		self.mlp = nn.Sequential(
			nn.Linear(inpCount,128),
			nn.ReLU(),
			nn.Linear(128,CLASS_COUNT)
		)

		# Load the trained Autoencoder
		self.ae = Autoencoder().to(DEVICE)
		self.ae.load_state_dict(torch.load(ae_source,weights_only=True))
		self.ae.eval()

	def forward(self, x):
		x = self.ae(x)
		x = torch.flatten(x, start_dim=1)  # Flattens (B, C, H, W) into (B, C*H*W)
		x = self.mlp(x)
		return x
	

def main():
	parser = argparse.ArgumentParser(description="My own version of a classification neural network, made in two stages: autoencoding and mlp classification")
	parser.add_argument("--train", "-t", action="store_true", help="Training the selected algorithm")
	parser.add_argument("--autoencoder", "-ae", type=str, help="Autoencoder source file location. Required for both training and running", required=True)
	parser.add_argument("--MLPSource", "-mlp", type=str, help="Source of the MLP network. Leave blank if training autoencoder")
	parser.add_argument("--imageInput", "-img", type=str, help="Source of image input for single runs. Not for training. Leave blank to benchmark the full training set")

	args = parser.parse_args()

	if args.train:
		if args.MLPSource:
			#Training MLP
			print("Starting MLP Training")

			#training...
			model = MLP(args.autoencoder).to(DEVICE)
			model.train()


			if False and input(f"Do you wish to overwrite \"{args.MLPSource}\"? Y/N") == "N": #replace False with check if save location is used
				print(f"Saved MLP at {args.MLPSource}_1.save")
			else:
				print(f"Saved MLP at {args.MLPSource}")
		else:
			#Training autoencoder
			print("Training Autoencoder")

			#training...
			model = Autoencoder().to(DEVICE)
			model.train()

			if False and input(f"Do you wish to overwrite \"{args.autoencoder}\"? Y/N") == "N": #replace False with check if save location is used
				print(f"Saved autoencoder at {args.autoencoder}_1.save")
			else:
				print(f"Saved autoencoder at {args.autoencoder}")
	else:
		#Evaluate Full Model
		if not args.MLPSource:
			print("MLP Source Required for Model Evaluation")
		else:
			model = MLP(args.autoencoder).to(DEVICE)
			model.eval()

			#if benchmark, load full test set
			#if single image specified

main()