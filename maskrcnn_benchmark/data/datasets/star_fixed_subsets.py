"""Named STAR pilot subsets. Formal table runs must leave these disabled."""

import os


STAR_TRAIN_FAST_200 = (
    352, 138, 461, 1078, 1047, 1136, 295, 152, 278, 137,
    270, 694, 219, 161, 607, 403, 553, 969, 93, 925,
    282, 647, 750, 902, 965, 1253, 497, 578, 376, 752,
    43, 124, 324, 1260, 813, 255, 665, 727, 515, 646,
    1144, 1227, 814, 1158, 1269, 828, 166, 336, 877, 374,
    594, 484, 818, 491, 1211, 284, 582, 803, 892, 1246,
    148, 1258, 471, 625, 500, 495, 789, 1252, 1148, 259,
    817, 1210, 777, 529, 439, 833, 1129, 348, 652, 943,
    1178, 473, 632, 1251, 1107, 131, 736, 1241, 906, 1224,
    1160, 449, 1141, 367, 114, 563, 433, 1222, 903, 1079,
    1140, 319, 1117, 1113, 560, 326, 462, 1185, 387, 99,
    672, 1231, 402, 215, 746, 1035, 487, 1040, 410, 799,
    434, 583, 421, 941, 915, 171, 1012, 153, 286, 881,
    274, 1111, 1110, 510, 249, 1204, 1206, 441, 679, 1228,
    1072, 802, 1182, 967, 685, 181, 477, 492, 622, 1041,
    561, 478, 331, 674, 211, 105, 1169, 49, 630, 1203,
    953, 844, 51, 91, 1266, 239, 210, 696, 981, 498,
    1171, 643, 430, 807, 180, 548, 831, 129, 449, 764,
    390, 636, 156, 258, 1115, 350, 460, 963, 781, 947,
    1193, 987, 835, 843, 1037, 503, 1195, 713, 1036, 1133,
)

STAR_TEST_MECH_60 = (
    873, 827, 991, 871, 825, 989, 842, 1255, 739, 839,
    676, 723, 740, 717, 837, 704, 1256, 662, 838, 167,
    847, 868, 1112, 865, 245, 978, 394, 177, 205, 1123,
    365, 187, 174, 86, 949, 670, 267, 276, 207, 305,
    535, 539, 545, 549, 550, 555, 564, 569, 573, 591,
    595, 597, 603, 613, 711, 793, 811, 1138, 1143, 1265,
)

STAR_TEST_HARD_20 = STAR_TEST_MECH_60[:20]

_SUBSETS = {
    "STAR_train_fast_200": ("train", STAR_TRAIN_FAST_200),
    "STAR_test_mech_60": ("test", STAR_TEST_MECH_60),
    "STAR_test_hard_20": ("test", STAR_TEST_HARD_20),
}

_ENV_BY_SPLIT = {
    "train": "STAR_TRAIN_FIXED_SUBSET",
    "test": "STAR_TEST_FIXED_SUBSET",
}


def get_star_fixed_subset_override(split):
    """Return subset metadata, or ``None`` when the default split is active."""
    env_name = _ENV_BY_SPLIT.get(str(split))
    if env_name is None:
        return None
    subset_name = os.environ.get(env_name, "").strip()
    if not subset_name:
        return None
    if subset_name not in _SUBSETS:
        raise ValueError(
            "Unknown {}={!r}; expected one of {}".format(
                env_name, subset_name, ", ".join(sorted(_SUBSETS))
            )
        )
    expected_split, declared_ids = _SUBSETS[subset_name]
    if expected_split != split:
        raise ValueError(
            "Subset {!r} is for split {!r}, not {!r}".format(
                subset_name, expected_split, split
            )
        )
    unique_ids = tuple(sorted(set(int(image_id) for image_id in declared_ids)))
    return {
        "name": subset_name,
        "env_name": env_name,
        "declared_ids": tuple(declared_ids),
        "unique_ids": unique_ids,
    }
