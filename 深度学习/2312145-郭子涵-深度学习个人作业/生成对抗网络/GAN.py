
import sys
print(sys.version) # python 3.6
import torch
import torch.nn as nn
import torchvision.datasets
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.utils as vutils
print(torch.__version__) # 1.0.1


import matplotlib.pyplot as plt

def show_imgs(x, new_fig=True):
    grid = vutils.make_grid(x.detach().cpu(), nrow=8, normalize=True, pad_value=0.3)
    grid = grid.transpose(0,2).transpose(0,1) # channels as last dimension
    if new_fig:
        plt.figure()
    plt.imshow(grid.numpy())

class Discriminator(torch.nn.Module):
    def __init__(self, inp_dim=784):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(inp_dim, 128)
        self.nonlin1 = nn.LeakyReLU(0.2)
        self.fc2 = nn.Linear(128, 1)
    def forward(self, x):
        x = x.view(x.size(0), 784) # flatten (bs x 1 x 28 x 28) -> (bs x 784)
        h = self.nonlin1(self.fc1(x))
        out = self.fc2(h)
        out = torch.sigmoid(out)
        return out

class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(z_dim, 128)
        self.nonlin1 = nn.LeakyReLU(0.2)
        self.fc2 = nn.Linear(128, 784)
    def forward(self, x):
        h = self.nonlin1(self.fc1(x))
        out = self.fc2(h)
        out = torch.tanh(out) # range [-1, 1]
        # convert to image 
        out = out.view(out.size(0), 1, 28, 28)
        return out

D = Discriminator()
print(D)
G = Generator()
print(G)


dataset = torchvision.datasets.FashionMNIST(root='./FashionMNIST/',
                       transform=transforms.Compose([transforms.ToTensor(),
                                                     transforms.Normalize((0.5,), (0.5,))]),
                       download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

ix=149
x, _ = dataset[ix]
plt.matshow(x.squeeze().numpy(), cmap=plt.cm.gray)
plt.colorbar()

# for one image:
Dscore = D(x)
Dscore

# How you can get a batch of images from the dataloader:
xbatch, _ = next(iter(dataloader))# 64 x 1 x 28 x 28: minibatch of 64 samples
xbatch.shape
D(xbatch) # 64x1 tensor: 64 predictions of probability of input being real.
D(xbatch).shape

show_imgs(xbatch)


x = torch.randn(2,2, requires_grad=True)
x
# no gradient yet at this point:
print(x.grad)

# %%
y=(x**2 + x)
z = y.sum()
z

z.backward()
x.grad

2*x+1

for p in G.parameters():
    print(p.grad)

torch.manual_seed(23231)
x1 = torch.Tensor([1, 2, 3, -3, -2])
y = torch.Tensor ([3, 6, 9, -9, -6]).view(5,1)
x2 = torch.randn(5)
x = torch.stack([x1, x2], dim=1) # 5 x 2 input. 5 datapoints, 2 dimensions.
# theta = torch.randn(1,2, requires_grad=True) # ~equal to:
theta = torch.nn.Parameter(torch.randn(1,2))
# we start theta at random initialization, the gradient will point us in the right direction.
print('x:\n', x)
print('y:\n', y)
print('theta at random initialization: ', theta)
thetatrace = [theta.data.clone()] # initial value, for logging

ypred = x @ theta.t() # matrix multiply; (N x 2) * (2 x 1) -> N x 1
print('ypred:\n', ypred)
loss = ((ypred-y)**2).mean() # mean squared error = MSE
print('mse loss: ', loss.item())
loss.backward()
print('dL / d theta:\n', theta.grad)
# let's move W in that direction
theta.data.add_(-0.1 * theta.grad.data)
# Now we will reset the gradient to zero.
theta.grad.zero_()
print('theta:\n', theta)
thetatrace.append(theta.data.clone()) # for logging

# Now let us plot in 2D what happened to theta during SGD optimization. In red is the true relation.
thetas = torch.cat(thetatrace, dim=0).numpy()
plt.figure()
plt.plot(thetas[:,0], thetas[:, 1], 'x-')
plt.plot(3, 0, 'ro')
plt.xlabel('theta[0]')
plt.ylabel('theta[1]')

torch.manual_seed(23801)
net = nn.Linear(2,1, bias=False)
optimizer = torch.optim.SGD(net.parameters(), lr=0.1) # do updates with `optimizer.step()`
# x, y defined above. In a real problem we would typically get different x, y "minibatches"
# of samples from a dataloader.
for i in range(100): # 10 optimization steps (gradient descent steps)
    ypred = net(x)
    loss = ((ypred-y)**2).mean() # mean squared error = MSE
    optimizer.zero_grad()
    loss.backward()
    # and instead of W.data -= 0.1 * W.grad we do:
    optimizer.step()
print(net.weight)


# Remember we have defined the discriminator and generator as:
D = Discriminator()
print(D)
G = Generator()
print(G)
# Now let's set up the optimizers
optimizerD = torch.optim.SGD(D.parameters(), lr=0.01)
optimizerG = torch.optim.SGD(G.parameters(), lr=0.01)

# and the BCE criterion which computes the loss above:
criterion = nn.BCELoss()

# STEP 1: Discriminator optimization step
x_real, _ = next(iter(dataloader))
lab_real = torch.ones(64, 1)
lab_fake = torch.zeros(64, 1)
# reset accumulated gradients from previous iteration
optimizerD.zero_grad()

D_x = D(x_real)
lossD_real = criterion(D_x, lab_real)

z = torch.randn(64, 100) # random noise, 64 samples, z_dim=100
x_gen = G(z).detach()
D_G_z = D(x_gen)
lossD_fake = criterion(D_G_z, lab_fake)

lossD = lossD_real + lossD_fake
lossD.backward()
optimizerD.step()

# print(D_x.mean().item(), D_G_z.mean().item())

optimizerG.zero_grad()

z = torch.randn(64, 100) # random noise, 64 samples, z_dim=100
D_G_z = D(G(z))
lossG = criterion(D_G_z, lab_real) # -log D(G(z))

lossG.backward()
optimizerG.step()

print(D_G_z.mean().item())


device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print('Device: ', device)
# Re-initialize D, G:
D = Discriminator().to(device)
G = Generator().to(device)
# Now let's set up the optimizers (Adam, better than SGD for this)
optimizerD = torch.optim.SGD(D.parameters(), lr=0.03)
optimizerG = torch.optim.SGD(G.parameters(), lr=0.03)
# optimizerD = torch.optim.Adam(D.parameters(), lr=0.0002)
# optimizerG = torch.optim.Adam(G.parameters(), lr=0.0002)
lab_real = torch.ones(64, 1, device=device)
lab_fake = torch.zeros(64, 1, device=device)


# for logging:
collect_x_gen = []
losses_D = []
losses_G = []
fixed_noise = torch.randn(64, 100, device=device)
fig = plt.figure() # keep updating this one
plt.ion()

for epoch in range(20): # 3 epochs
    lossD_epoch = []
    lossG_epoch = []
    for i, data in enumerate(dataloader, 0):
        # STEP 1: Discriminator optimization step
        x_real, _ = next(iter(dataloader))
        x_real = x_real.to(device)
        # reset accumulated gradients from previous iteration
        optimizerD.zero_grad()

        D_x = D(x_real)
        lossD_real = criterion(D_x, lab_real)

        z = torch.randn(64, 100, device=device) # random noise, 64 samples, z_dim=100
        x_gen = G(z).detach()
        D_G_z = D(x_gen)
        lossD_fake = criterion(D_G_z, lab_fake)

        lossD = lossD_real + lossD_fake
        lossD.backward()
        optimizerD.step()

        # STEP 2: Generator optimization step
        # reset accumulated gradients from previous iteration
        optimizerG.zero_grad()

        z = torch.randn(64, 100, device=device) # random noise, 64 samples, z_dim=100
        x_gen = G(z)
        D_G_z = D(x_gen)
        lossG = criterion(D_G_z, lab_real) # -log D(G(z))

        lossG.backward()
        optimizerG.step()
        #  每次记录 loss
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
            print('e{}.i{}/{} last mb D(x)={:.4f} D(G(z))={:.4f} Avg D loss={:.4f} Avg G loss={:.4f}' .format(
                epoch, i, len(dataloader), D_x.mean().item(), D_G_z.mean().item(),avg_lossD,avg_lossG))
    # End of epoch
    x_gen = G(fixed_noise)
    collect_x_gen.append(x_gen.detach().clone())

for x_gen in collect_x_gen:
    show_imgs(x_gen)

plt.ioff()
plt.figure()
plt.plot(losses_D)
#plt.xlabel("Iteration")
#plt.ylabel("Loss")
plt.title("Discriminator Loss")



plt.figure()
plt.plot(losses_G)
plt.title("Generator Loss")
plt.show()

import torch
import matplotlib.pyplot as plt

# 自定义8组随机噪声 (每个是100维，G的输入维度)
custom_noise = torch.randn(8, 100, device=device)

# 使用生成器生成图像
generated_imgs = G(custom_noise).detach().cpu()

# 展示生成的图像
def show_images(imgs, title="Generated Images"):
    imgs = (imgs + 1) / 2  # [-1,1] -> [0,1] for visualization
    fig, axes = plt.subplots(1, 8, figsize=(16, 2))
    for i in range(8):
        axes[i].imshow(imgs[i][0], cmap="gray")  # [0][0] for 1 channel
        axes[i].axis('off')
    plt.suptitle(title)
    plt.show()

show_images(generated_imgs, title="8 Custom Noise Samples")


import torch
import matplotlib.pyplot as plt

# ---------- 图像可视化 ----------
def show_image_grid(imgs, title=""):
    imgs = (imgs + 1) / 2  # [-1,1] -> [0,1]
    fig, axes = plt.subplots(1, 8, figsize=(16, 2))
    for i in range(8):
        axes[i].imshow(imgs[i][0], cmap="gray")
        axes[i].axis('off')
    plt.suptitle(title)
    plt.show()

# ---------- 亮度/对比度/L2计算 ----------
def get_brightness(imgs):
    return imgs.mean(dim=[1, 2, 3])

def get_contrast(imgs):
    return imgs.std(dim=[1, 2, 3])

def compute_l2_distance(imgs1, imgs2):
    return ((imgs1 - imgs2) ** 2).mean(dim=[1, 2, 3])

# ---------- 分析函数 ----------
def analyze_latent_dimensions(G, base_noise, selected_dims, variations=[-10.0, 0.0, 10.0]):
    for dim in selected_dims:
        print(f"\n=== Varying latent dimension {dim.item()} ===")
        imgs_list = []

        # 1. 生成对应变化的图像
        for val in variations:
            modified_noise = base_noise.clone()
            modified_noise[:, dim] = val
            with torch.no_grad():
                imgs = G(modified_noise).cpu()
            imgs_list.append(imgs)
            show_image_grid(imgs, title=f"Dim {dim.item()} = {val}")

        # 2. 量化分析
        brightness = [get_brightness(imgs) for imgs in imgs_list]
        contrast = [get_contrast(imgs) for imgs in imgs_list]
        l2_diffs = [compute_l2_distance(imgs_list[i], imgs_list[i + 1]) for i in range(len(imgs_list) - 1)]

        # 3. 打印结果
        for i, val in enumerate(variations):
            print(f"Value = {val:>5}: Brightness = {brightness[i].mean():.4f}, Contrast = {contrast[i].mean():.4f}")
        for i in range(len(l2_diffs)):
            print(f"L2 Diff (val {variations[i]} → {variations[i+1]}): {l2_diffs[i].mean():.4f}")

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
base_noise = torch.randn(8, 100, device=device)
torch.manual_seed(42)
selected_dims = torch.randint(0, 100, (5,))
print(f"Selected dimensions: {selected_dims.tolist()}")

# 调用分析函数
analyze_latent_dimensions(G, base_noise, selected_dims, variations=[-10.0, 0.0, 10.0])



