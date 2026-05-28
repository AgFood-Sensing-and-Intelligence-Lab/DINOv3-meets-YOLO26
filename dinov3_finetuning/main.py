from dinov3.data.datasets import ImageNet
from tqdm import tqdm

# im_dir = r'D:\Dataset\WeedData\WeedFoundationData\img_collection_ALive_xlab'
# extra_dir = r'D:\Dataset\WeedData\WeedFoundationData\extra_collection_ALive_xlab'

# im_dir = r'D:\Dataset\WeedData\WeedFoundationData\linear_probing\img_test_2025_lettuce'
# extra_dir = r'D:\Dataset\WeedData\WeedFoundationData\linear_probing\extra_test_2025_lettuce'

im_dir = r'D:\Dataset\WeedData\WeedFoundationData\linear_probing\img_test_no_generic_weed'
extra_dir = r'D:\Dataset\WeedData\WeedFoundationData\linear_probing\extra_test_no_generic_weed'


for split in tqdm(ImageNet.Split):
    dataset = ImageNet(split=split, root=im_dir, extra=extra_dir)
    dataset.dump_extra()
    print(f"{split}: {len(dataset)} images")