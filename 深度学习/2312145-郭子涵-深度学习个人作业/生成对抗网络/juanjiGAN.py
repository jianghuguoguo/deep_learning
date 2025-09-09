import sys
print(sys.version)
import torch
import torch.nn as nn
import torchvision.datasets
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.utils as vutils
import matplotlib.pyplot as plt

# ----------- 卷积判别器 -----------
class ConvDiscriminator(nn.Module):
    def __init__(self):
        super(ConvDiscriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),   # 28x28 -> 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), # 14x14 -> 7x7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(128*7*7, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.main(x)

# ----------- 卷积生成器 -----------
class ConvGenerator(nn.Module):
    def __init__(self, z_dim=100):
        super(ConvGenerator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128*7*7),
            nn.BatchNorm1d(128*7*7),
            nn.ReLU(True)
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False), # 7x7 -> 14x14
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),   # 14x14 -> 28x28
            nn.Tanh()
        )
    def forward(self, z):
        x = self.fc(z)
        x = x.view(z.size(0), 128, 7, 7)
        x = self.deconv(x)
        return x

def show_imgs(x, new_fig=True):
    grid = vutils.make_grid(x.detach().cpu(), nrow=8, normalize=True, pad_value=0.3)
    grid = grid.transpose(0,2).transpose(0,1)
    if new_fig:
        plt.figure()
    plt.imshow(grid.numpy())

# ----------- 数据集 -----------
dataset = torchvision.datasets.FashionMNIST(
    root='./FashionMNIST/',
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ]),
    download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print('Device: ', device)

# ----------- 实例化网络 -----------
D = ConvDiscriminator().to(device)
G = ConvGenerator().to(device)
print(D)
print(G)

optimizerD = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizerG = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
criterion = nn.BCELoss()

lab_real = torch.ones(64, 1, device=device)
lab_fake = torch.zeros(64, 1, device=device)

# ----------- 训练主循环 -----------
collect_x_gen = []
losses_D = []
losses_G = []
fixed_noise = torch.randn(64, 100, device=device)
fig = plt.figure()
plt.ion()

for epoch in range(5):
    lossD_epoch = []
    lossG_epoch = []
    for i, (x_real, _) in enumerate(dataloader):
        x_real = x_real.to(device)
        b_size = x_real.size(0)
        real_labels = torch.ones(b_size, 1, device=device)
        fake_labels = torch.zeros(b_size, 1, device=device)

        # 1. 训练判别器
        optimizerD.zero_grad()
        D_x = D(x_real)
        lossD_real = criterion(D_x, real_labels)

        z = torch.randn(b_size, 100, device=device)
        x_gen = G(z).detach()
        D_G_z = D(x_gen)
        lossD_fake = criterion(D_G_z, fake_labels)

        lossD = lossD_real + lossD_fake
        lossD.backward()
        optimizerD.step()

        # 2. 训练生成器
        optimizerG.zero_grad()
        z = torch.randn(b_size, 100, device=device)
        x_gen = G(z)
        D_G_z = D(x_gen)
        lossG = criterion(D_G_z, real_labels)
        lossG.backward()
        optimizerG.step()

        lossD_epoch.append(lossD.item())
        lossG_epoch.append(lossG.item())

        if i % 100 == 0:
            x_gen = G(fixed_noise)
            show_imgs(x_gen, new_fig=False)
            fig.canvas.draw()
            avg_lossD = sum(lossD_epoch) / len(lossD_epoch)
            avg_lossG = sum(lossG_epoch) / len(lossG_epoch)
            losses_D.append(avg_lossD)
            losses_G.append(avg_lossG)
            print('e{}.i{}/{} last mb D(x)={:.4f} D(G(z))={:.4f} Avg D loss={:.4f} Avg G loss={:.4f}'.format(
                epoch, i, len(dataloader), D_x.mean().item(), D_G_z.mean().item(), avg_lossD, avg_lossG))
    # End of epoch
    x_gen = G(fixed_noise)
    collect_x_gen.append(x_gen.detach().clone())

for x_gen in collect_x_gen:
    show_imgs(x_gen)

plt.ioff()
plt.figure()
plt.plot(losses_D)
plt.title("Discriminator Loss")
plt.figure()
plt.plot(losses_G)
plt.title("Generator Loss")
plt.show()

