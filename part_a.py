from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import torch
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def load_MNIST():
	transform = transforms.Compose([transforms.ToTensor()])
	mnist_train = datasets.MNIST(root='./data', train=True, transform=transform, download=True)
	mnist_test = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
	mnist_labels_combine = torch.cat([mnist_train.targets, mnist_test.targets], dim=0)
	mnist_imgs_combine = torch.cat(
		[mnist_train.data.unsqueeze(1).float() / 255.0, mnist_test.data.unsqueeze(1).float() / 255.0], dim=0)
	return mnist_imgs_combine, mnist_labels_combine


def flatten_imgs(images, pixels):
	imgs_flattened = images.reshape(images.shape[0], pixels)
	return imgs_flattened


def split_data(data, labels, training_size, validation_size, test_size):
	X_train, X_temp, y_train, y_temp = train_test_split(data, labels, test_size=(validation_size + test_size),
														random_state=42)
	X_validation, X_test, y_validation, y_test = train_test_split(X_temp, y_temp,
																  test_size=(test_size / (validation_size + test_size)),
																  random_state=42)
	return X_train, X_validation, X_test, y_train, y_validation, y_test


def select_classes(data, targets, class_a, class_b):
	idx = (targets == class_a) | (targets == class_b)
	data_binary = data[idx]
	targets_binary = targets[idx]
	return data_binary, targets_binary


def evaluate_model(data_loader, w, b):
	loss, correct, total = 0, 0, 0
	for X_batch, y_batch in data_loader:
		z = X_batch.matmul(w) + b
		y_pred = 1.0 / (1.0 + torch.exp(-z))
		loss_val = -torch.mean(
			y_batch * torch.log(y_pred + 1e-8) + (1 - y_batch) * torch.log(1 - y_pred + 1e-8))
		loss += loss_val.item()
		preds_val = (y_pred >= 0.5).float()
		correct += (preds_val == y_batch).sum().item()
		total += y_batch.size(0)
	avg_loss = loss / len(data_loader)
	acc = correct / total
	return avg_loss, acc


def manual_logistic_regression_gradient_descent(training_loader, validation_loader, test_loader, max_epochs,
												learning_rate=0.01, tolerance=1e-4):
	D = 28 * 28
	# check *0.01
	w = torch.randn(D)
	b = torch.zeros(1)
	# loss_history = []
	
	train_losses, val_losses = [], []
	train_accuracies, val_accuracies = [], []
	for epoch in range(max_epochs):
		total_loss = 0
		correct = 0
		total = 0
		for X_training_batch, y_training_batch in training_loader:
			z = X_training_batch.matmul(w) + b
			y_training_pred = 1.0 / (1.0 + torch.exp(-z))
			loss = -torch.mean(
				y_training_batch * torch.log(y_training_pred + 1e-8) + (1 - y_training_batch) * torch.log(
					1 - y_training_pred + 1e-8)
			)
			error = (y_training_pred - y_training_batch)
			dw = (1.0 / X_training_batch.size(0)) * X_training_batch.T.matmul(error)
			db = torch.mean(error)
			with torch.no_grad():
				w = w - learning_rate * dw
				b = b - learning_rate * db
			total_loss += loss.item()
			# accuracy
			preds = (y_training_pred >= 0.5).float()
			correct += (preds == y_training_batch).sum().item()
			total += y_training_batch.size(0)
		
		avg_training_loss = total_loss / len(training_loader)
		training_acc = correct / total
		
		avg_val_loss, val_acc = evaluate_model(validation_loader, w, b)
		train_losses.append(avg_training_loss)
		val_losses.append(avg_val_loss)
		train_accuracies.append(training_acc)
		val_accuracies.append(val_acc)
		print(
			f"Epoch {epoch + 1}/{max_epochs}, Train Loss: {avg_training_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Train Acc: {training_acc:.4f}, Val Acc: {val_acc:.4f}")
		
		# convergence check
		if len(val_losses) > 1 and abs(val_losses[-1] - val_losses[-2]) < tolerance:
			print(f"Converged at epoch {epoch + 1}")
			break
	# test
	avg_test_loss, test_acc = evaluate_model(test_loader, w, b)
	return train_losses, train_accuracies, val_losses, val_accuracies, avg_test_loss, test_acc, w, b


# print(f"Epoch {epoch + 1}/{max_epochs}, Loss: {total_loss / len(data_loader):.4f}")
def softmax(z):
	exp_z = torch.exp(z - z.max(dim=1, keepdim=True)[0])
	return exp_z / exp_z.sum(dim=1, keepdim=True)


def cross_entropy(y_pred, y_true):
	y_one_hot = torch.zeros_like(y_pred)
	y_one_hot[range(len(y_true)), y_true] = 1
	loss = -torch.mean(torch.sum(y_one_hot * torch.log(y_pred + 1e-8), dim=1))
	return loss


def accuracy(y_pred, y_true):
	preds = torch.argmax(y_pred, dim=1)
	return (preds == y_true).float().mean().item()


def softmax_regression_batch(X, y, W, b, lr=0.01):
	z = X.matmul(W) + b
	y_pred = softmax(z)
	loss = cross_entropy(y_pred, y)
	y_one_hot = torch.zeros_like(y_pred)
	y_one_hot[range(len(y)), y] = 1
	error = (y_pred - y_one_hot) / X.shape[0]
	dw = X.T.matmul(error)
	db = error.sum(dim=0)
	with torch.no_grad():
		W -= lr * dw
		b -= lr * db
	
	return loss, W, b


def softmax_regression(train_loader, val_loader, test_loader, max_epochs, lr=0.01, tolerance=1e-4):
	W = torch.randn(28 * 28, 10) * 0.01
	b = torch.zeros(10)
	# train_loader = DataLoader(train_data, batch_size, shuffle=True)
	# val_loader = DataLoader(validation_dataset, batch_size, shuffle=False)
	# test_loader=DataLoader(test_dataset, batch_size, shuffle=False)
	train_losses, val_losses = [], []
	train_accs, val_accs = [], []
	
	best_val_loss = float('inf')
	for epoch in range(max_epochs):
		total_loss, total_acc = 0, 0
		for X_batch, y_batch in train_loader:
			loss, W, b = softmax_regression_batch(X_batch, y_batch, W, b, lr)
			total_loss += loss.item()
			y_pred = softmax(X_batch.matmul(W) + b)
			total_acc += accuracy(y_pred, y_batch) * X_batch.shape[0]
		avg_train_loss = total_loss / len(train_loader)
		train_acc = total_acc / len(train_loader.dataset)
		val_loss, val_acc = 0, 0
		with torch.no_grad():
			for X_val_batch, y_val_batch in val_loader:
				y_val_pred = softmax(X_val_batch.matmul(W) + b)
				val_loss += cross_entropy(y_val_pred, y_val_batch).item()
				val_acc += accuracy(y_val_pred, y_val_batch) * X_val_batch.shape[0]
		
		avg_val_loss = val_loss / len(val_loader)
		val_acc = val_acc / len(val_loader.dataset)
		
		train_losses.append(avg_train_loss)
		val_losses.append(avg_val_loss)
		train_accs.append(train_acc)
		val_accs.append(val_acc)
		print(f"Epoch {epoch + 1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
			  f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
		
		# Convergence check
		if len(val_losses) > 1 and abs(val_losses[-1] - val_losses[-2]) < tolerance:
			print(f"Converged at epoch {epoch + 1}")
			break
	
	all_preds, all_labels = [], []
	test_loss, test_acc = 0, 0
	with torch.no_grad():
		for X_test, y_test in test_loader:
			# z = X_test.matmul(W) + b
			# y_test_pred = softmax(z)
			# test_loss += cross_entropy(y_pred, y_test).item()
			# all_preds.extend(torch.argmax(y_pred, dim=1).numpy())
			# all_labels.extend(y_test.numpy())
			# test_acc += accuracy(y_pred, y_test) * X_test.shape[0]
			z_test = X_test.matmul(W) + b
			y_test_pred = softmax(z_test)
			test_loss += cross_entropy(y_test_pred, y_test).item()
			preds = torch.argmax(y_test_pred, dim=1)
			all_preds.extend(preds.tolist())
			all_labels.extend(y_test.tolist())
			test_acc += accuracy(y_test_pred, y_test) * X_test.size(0)
	avg_test_loss = test_loss / len(test_loader)
	test_acc = test_acc / len(test_loader.dataset)
	all_preds = torch.tensor(all_preds)
	all_labels = torch.tensor(all_labels)
	return train_losses, train_accs, val_losses, val_accs, avg_test_loss, test_acc, all_preds, all_labels, W, b


class pytorch_softmax_regression(nn.Module):
	def __init__(self, input_size, num_classes):
		super(pytorch_softmax_regression, self).__init__()
		self.linear = nn.Linear(input_size, num_classes)
	
	def forward(self, x):
		return self.linear(x)


def softmax_regression_builtin(train_loader, val_loader, test_loader, max_epochs, lr=0.01, tolerance=1e-4):
	model = pytorch_softmax_regression(28 * 28, 10)
	lce = nn.CrossEntropyLoss()
	optimizer = optim.SGD(model.parameters(), lr)
	# train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
	# val_loader = DataLoader(validation_dataset, batch_size, shuffle=False)
	# test_loader = DataLoader(test_dataset, batch_size, shuffle=False)
	train_losses, val_losses, train_accs, val_accs = [], [], [], []
	for epoch in range(max_epochs):
		model.train()
		total_loss, correct, total = 0, 0, 0
		for X_batch, y_batch in train_loader:
			optimizer.zero_grad()
			outputs = model(X_batch)
			loss = lce(outputs, y_batch.long())
			loss.backward()
			optimizer.step()
			total_loss += loss.item()
			_, predicted = torch.max(outputs, 1)
			correct += (predicted == y_batch).sum().item()
			total += y_batch.size(0)
		train_loss = total_loss / len(train_loader)
		train_acc = correct / total
		
		
		model.eval()
		val_loss, val_correct, val_total = 0, 0, 0
		with torch.no_grad():
			for X_val, y_val in val_loader:
				val_outputs = model(X_val)
				loss = lce(val_outputs, y_val.long())
				val_loss += loss.item()
				_, val_pred = torch.max(val_outputs, 1)
				val_correct += (val_pred == y_val).sum().item()
				val_total += y_val.size(0)
		val_loss /= len(val_loader)
		val_acc = val_correct / val_total
		
		train_losses.append(train_loss)
		val_losses.append(val_loss)
		train_accs.append(train_acc)
		val_accs.append(val_acc)
		
		print(
			f"Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
		if len(val_losses) > 1 and abs(val_losses[-1] - val_losses[-2]) < tolerance:
			print(f"Converged at epoch {epoch + 1}")
			break
	
	model.eval()
	test_loss, test_correct, test_total = 0, 0, 0
	all_preds, all_labels = [], []
	with torch.no_grad():
		for X_test, y_test in test_loader:
			outputs = model(X_test)
			loss = lce(outputs, y_test.long())
			test_loss += loss.item()
			_, preds = torch.max(outputs, 1)
			all_preds.extend(preds.numpy())
			all_labels.extend(y_test.numpy())
			test_correct += (preds == y_test).sum().item()
			test_total += y_test.size(0)
	
	avg_test_loss = test_loss / len(test_loader)
	test_acc = test_correct / test_total
	
	all_preds = torch.tensor(all_preds)
	all_labels = torch.tensor(all_labels)
	return train_losses, train_accs, val_losses, val_accs, test_acc, avg_test_loss, all_preds, all_labels


def per_class_accuracy(all_preds, all_labels, num_classes=10):
	per_class_acc = {}
	for c in range(num_classes):
		mask = (all_labels == c)
		if mask.sum().item() > 0:
			acc = (all_preds[mask] == all_labels[mask]).float().mean().item()
			per_class_acc[c] = acc
		else:
			per_class_acc[c] = float('nan')  
	return per_class_acc

