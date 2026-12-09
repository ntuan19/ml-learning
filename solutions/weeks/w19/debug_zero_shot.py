"""Debug drill D1: zero-shot classification on an Oxford-IIIT Pet style dataset.

Setting: the dataset gives you image files named <Breed>_<n>.jpg and the official
integer labels from annotations/list.txt. The code recovers the 37 breed names from
the file names, writes one CLIP prompt per breed ("a photo of a {}, a type of pet.",
CLIP section 3.1.4), embeds the prompts, and labels every image with its most
similar prompt, exactly as a CLIP zero-shot classifier does. A small deterministic
stand-in replaces the real CLIP encoders, so this runs anywhere in a second.

Symptom: zero-shot accuracy is about 0.11, where the CLIP paper reports 0.87 for
this kind of model, and the retrieval demo shows the model clearly recognizes the
breeds. The confusion matrix is a near-permutation: almost every image of a breed
lands in one single other class, and four breeds are perfect. Nothing crashes and
there are no warnings. Find the one silent bug and fix it. Run
`python weeks/w19/debug_zero_shot.py` to see it.
"""
import zlib

import torch
import torch.nn.functional as F

TEMPLATE = "a photo of a {}, a type of pet."
_BREEDS = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau", "Maine_Coon",
    "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx", "american_bulldog",
    "american_pit_bull_terrier", "basset_hound", "beagle", "boxer", "chihuahua",
    "english_cocker_spaniel", "english_setter", "german_shorthaired", "great_pyrenees", "havanese",
    "japanese_chin", "keeshond", "leonberger", "miniature_pinscher", "newfoundland", "pomeranian",
    "pug", "saint_bernard", "samoyed", "scottish_terrier", "shiba_inu", "staffordshire_bull_terrier",
    "wheaten_terrier", "yorkshire_terrier",
]


def encode_text(prompts: list[str], dim: int = 64) -> torch.Tensor:
    """Stand-in for CLIP's text tower: a fixed random unit vector per prompt string."""
    out = []
    for p in prompts:
        g = torch.Generator().manual_seed(zlib.crc32(p.encode()))
        out.append(torch.randn(dim, generator=g))
    return F.normalize(torch.stack(out), dim=-1)


def make_dataset(per_class: int = 20, noise: float = 0.5, seed: int = 0):
    """Stand-in for the real loader: file names, official labels and image embeddings.

    As in the real list.txt, class ids follow the breeds in case-insensitive
    alphabetical order (Abyssinian = 0, american_bulldog = 1, ...).
    """
    official = sorted(_BREEDS, key=str.lower)
    g = torch.Generator().manual_seed(seed)
    files, labels, embs = [], [], []
    for cid, breed in enumerate(official):
        center = encode_text([TEMPLATE.format(breed.replace("_", " "))])[0]
        for n in range(per_class):
            files.append(f"{breed}_{n + 1}.jpg")
            labels.append(cid)
            embs.append(center + noise * torch.randn(center.shape, generator=g) / center.numel() ** 0.5)
    return files, torch.tensor(labels), F.normalize(torch.stack(embs), dim=-1)


def class_names_from_files(files: list[str]) -> list[str]:
    """Breed names, one per class id, recovered from '<Breed>_<n>.jpg' file names."""
    breeds = {f.rsplit("_", 1)[0] for f in files}
    # Class ids follow the CASE-INSENSITIVE order of list.txt; plain sorted() puts every
    # capitalized cat breed before every lowercase dog breed and shifts most ids.
    return [b.replace("_", " ") for b in sorted(breeds, key=str.lower)]


def zero_shot_predict(image_embs: torch.Tensor, class_names: list[str]) -> torch.Tensor:
    """Predicted class id per image: argmax over cosine similarity with each prompt."""
    text = encode_text([TEMPLATE.format(c) for c in class_names])
    return (F.normalize(image_embs, dim=-1) @ text.T).argmax(dim=-1)


def accuracy(files, labels, image_embs) -> float:
    pred = zero_shot_predict(image_embs, class_names_from_files(files))
    return float((pred == labels).float().mean())


if __name__ == "__main__":
    files, labels, embs = make_dataset()
    print(f"zero-shot accuracy = {accuracy(files, labels, embs):.3f}   (a correct pipeline gets 1.000 on this data)")
