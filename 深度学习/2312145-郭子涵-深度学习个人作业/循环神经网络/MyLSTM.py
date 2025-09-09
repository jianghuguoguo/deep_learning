from __future__ import unicode_literals, print_function, division  

from io import open
import glob
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

import numpy as np
import matplotlib.pyplot as plt

import unicodedata
import string
import random
import time
import math
import matplotlib.ticker as ticker

# 设备设置
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
print('Using PyTorch version:', torch.__version__, ' Device:', device)

# 路径拼接，保证无论在哪里运行都能找到数据
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, 'data', 'names', '*.txt')

def findFiles(path): return glob.glob(path)

files = findFiles(data_path)
print("Found files:", files)

all_letters = string.ascii_letters + " .,;'"
n_letters = len(all_letters)

# Turn a Unicode string to plain ASCII
def unicodeToAscii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s)
        if unicodedata.category(c) != 'Mn'
        and c in all_letters
    )

print(unicodeToAscii('Ślusàrski'))

# Build the category_lines dictionary, a list of names per language
category_lines = {}
all_categories = []

# Read a file and split into lines
def readLines(filename):
    lines = open(filename, encoding='utf-8').read().strip().split('\n')
    return [unicodeToAscii(line) for line in lines]

# 用 files 变量遍历，保证和打印一致
for filename in files:
    category = os.path.splitext(os.path.basename(filename))[0]
    all_categories.append(category)
    lines = readLines(filename)
    category_lines[category] = lines

n_categories = len(all_categories)
print("Number of categories:", n_categories)
print("All categories:", all_categories)

if n_categories == 0:
    raise RuntimeError("No data files found! Please check your data/names/ directory.")

# Find letter index from all_letters, e.g. "a" = 0
def letterToIndex(letter):
    return all_letters.find(letter)

# Just for demonstration, turn a letter into a <1 x n_letters> Tensor
def letterToTensor(letter):
    tensor = torch.zeros(1, n_letters)
    tensor[0][letterToIndex(letter)] = 1
    return tensor

# Turn a line into a <line_length x 1 x n_letters>,
# or an array of one-hot letter vectors
def lineToTensor(line):
    tensor = torch.zeros(len(line), 1, n_letters)
    for li, letter in enumerate(line):
        tensor[li][0][letterToIndex(letter)] = 1
    return tensor

print(letterToTensor('J'))
print(lineToTensor('Jones').size())

class MyLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MyLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # LSTM门控：输入x和上一时刻的h连接为输入，输出h维度
        self.W_f = nn.Linear(input_size + hidden_size, hidden_size)  # 忘记门
        self.W_i = nn.Linear(input_size + hidden_size, hidden_size)  # 输入门
        self.W_c = nn.Linear(input_size + hidden_size, hidden_size)  # 候选记忆
        self.W_o = nn.Linear(input_size + hidden_size, hidden_size)  # 输出门

        # 输出层：hidden → output
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, input_seq):
        """
        input_seq: Tensor of shape [seq_len, input_size]
        """
        h_t = torch.zeros(self.hidden_size, device=input_seq.device)
        c_t = torch.zeros(self.hidden_size, device=input_seq.device)

        for x_t in input_seq:
            combined = torch.cat((x_t, h_t), dim=0)  # [input_size + hidden_size]

            f_t = torch.sigmoid(self.W_f(combined))  # 忘记门
            i_t = torch.sigmoid(self.W_i(combined))  # 输入门
            c_hat_t = torch.tanh(self.W_c(combined))  # 候选记忆
            o_t = torch.sigmoid(self.W_o(combined))  # 输出门

            c_t = f_t * c_t + i_t * c_hat_t  # 单元状态更新
            h_t = o_t * torch.tanh(c_t)      # 隐藏状态更新

        output = self.fc(h_t)  # 最后一个时间步的隐藏状态用于分类
        return output

n_hidden = 64
rnn = MyLSTM(n_letters, n_hidden, n_categories).to(device)
optimizer = torch.optim.Adam(rnn.parameters(), lr=0.005)

print(rnn)

def categoryFromOutput(output):
    top_n, top_i = output.topk(1)
    category_i = top_i[0].item()
    return all_categories[category_i], category_i

def randomChoice(l):
    return l[random.randint(0, len(l) - 1)]

def randomTrainingExample():
    category = randomChoice(all_categories)
    line = randomChoice(category_lines[category])
    category_tensor = torch.tensor([all_categories.index(category)], dtype=torch.long, device=device)
    line_tensor = lineToTensor(line).to(device)
    return category, line, category_tensor, line_tensor

for i in range(10):
    category, line, category_tensor, line_tensor = randomTrainingExample()
    print('category =', category, '/ line =', line)

criterion = nn.NLLLoss()

def train(category_tensor, line_tensor):
    optimizer.zero_grad()

    output = rnn(line_tensor.squeeze(1))  # output shape: [num_classes]
    output = torch.log_softmax(output, dim=0)  # → shape: [num_classes]
    output = output.unsqueeze(0)              # → shape: [1, num_classes] to match batch

    loss = criterion(output, category_tensor)
    loss.backward()

    optimizer.step()

    return output, loss.item()

n_iters = 200000 #总训练迭代次数
print_every = 5000 #每隔5000次打印一次训练进度
plot_every = 1000 #每个1000次记录以下损失和精确度

# Keep track of losses for plotting
current_loss = 0
all_losses = []
accuracies = []
correct_count = 0

def timeSince(since):
    now = time.time()
    s = now - since
    m = math.floor(s / 60)
    s -= m * 60
    return '%dm %ds' % (m, s)

start = time.time()

for iter in range(1, n_iters + 1):
    category, line, category_tensor, line_tensor = randomTrainingExample()
    output, loss = train(category_tensor, line_tensor)
    current_loss += loss

    # Check accuracy
    guess, guess_i = categoryFromOutput(output[-1])
    if guess == category:
        correct_count += 1

    # Print iter number, loss, name and guess
    if iter % print_every == 0:
        guess, guess_i = categoryFromOutput(output[-1])
        correct = '✓' if guess == category else '✗ (%s)' % category
        print('%d %d%% (%s) %.4f %s / %s %s' % (iter, iter / n_iters * 100, timeSince(start), loss, line, guess, correct))

    # Add current loss avg to list of losses
    if iter % plot_every == 0:
        all_losses.append(current_loss / plot_every)
        accuracies.append(correct_count / plot_every)  # Add accuracy
        current_loss = 0
        correct_count = 0

plt.figure()
plt.plot(all_losses)
plt.title('validation loss')
plt.figure()
plt.plot(accuracies)
plt.title('validation accuracy')

# Keep track of correct guesses in a confusion matrix
confusion = torch.zeros(n_categories, n_categories)
n_confusion = 10000

def evaluate(line_tensor):
    with torch.no_grad():
        output = rnn(line_tensor.squeeze(1))
        output = torch.log_softmax(output, dim=0)
        return output

print("Number of categories:", len(all_categories))
print("All categories:", all_categories)

# Go through a bunch of examples and record which are correctly guessed
for i in range(n_confusion):
    category, line, category_tensor, line_tensor = randomTrainingExample()
    output = evaluate(line_tensor)
    guess, guess_i = categoryFromOutput(output)
    category_i = all_categories.index(category)
    confusion[category_i][guess_i] += 1

# Normalize by dividing every row by its sum
for i in range(n_categories):
    confusion[i] = confusion[i] / confusion[i].sum()

# Set up plot
fig = plt.figure()
ax = fig.add_subplot(111)
cax = ax.matshow(confusion.numpy())
fig.colorbar(cax)

# Set up axes
ax.set_xticklabels([''] + all_categories, rotation=90)
ax.set_yticklabels([''] + all_categories)

# Force label at every tick
ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
ax.yaxis.set_major_locator(ticker.MultipleLocator(1))

plt.show()