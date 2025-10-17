from torch.utils.data import Dataset
import random


class Undersampler(Dataset):
    def __init__(self, dataset, ratios):
        self.dataset = dataset
        self.indices = self._create_balanced_indices(ratios)
        self.classes = dataset.classes  # 添加这行

    def _create_balanced_indices(self, ratios):
        # Group indices by class
        class_indices = {i: [] for i in range(len(ratios))}
        for idx, (_, label) in enumerate(self.dataset):
            class_indices[label].append(idx)

        # Find target size for Normal class (class 1)
        min_class_size = min(len(class_indices[0]), len(class_indices[2]))  # Get size of smallest class
        target_sizes = {
            0: min_class_size,  # Attack (1:1:3 ratio)
            1: min_class_size * 3,  # Normal (3x)
            2: min_class_size  # Suspicious (1:1:3 ratio)
        }

        # Sample indices
        balanced_indices = []
        for class_idx, target_size in target_sizes.items():
            sampled = random.sample(class_indices[class_idx], min(target_size, len(class_indices[class_idx])))
            balanced_indices.extend(sampled)

        random.shuffle(balanced_indices)
        return balanced_indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]