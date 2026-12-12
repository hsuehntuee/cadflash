"""The six generator families are frozen: seeds 0-31 must give the same programs and the same
voxel targets as before M2 (hashes recorded from the M1 tree, commit 1f6367f, before any M2 change:
the polygon limit, decision 0021 and the kernel changes must not move the benchmark)."""
import hashlib
import json

import numpy as np
import pytest

from cadflash.track_a.generator import FAMILIES, generate


def sample_hash(smp) -> str:
    """Hash of the program (canonical JSON), the target grid and its frame."""
    pj = json.dumps([a.to_dict() for a in smp.program], sort_keys=True, separators=(",", ":"))
    g = np.ascontiguousarray(smp.target_grid)
    blob = (pj.encode() + b"|" + np.packbits(g).tobytes() + repr(g.shape).encode()
            + repr([round(float(x), 9) for x in smp.origin]).encode() + repr(round(float(smp.pitch), 12)).encode())
    return hashlib.sha256(blob).hexdigest()[:16]


GOLDEN = {
    "plate_holes": [
        "e152562383841411", "f72b7fd4d49ae9d5", "f59f2eb9e8782516", "76ac64ab48b9c0ae",
        "3586060b2589f4db", "1e44cc0c376be647", "9fe0f8af33762426", "b7920f3239da9a42",
        "fb94b8bf5995d7f5", "50849abb78b311f1", "f3366978d45101ce", "6ef99ab0c61c2c4b",
        "505db0bb60606866", "d56394a693bbe9d1", "82d65a0e82771e82", "cb01d50500ce8fa2",
        "62ea87d2c0f4d9bc", "19eba06f3cb731e4", "82ddb4c7089ba099", "75d56cd90b21caf9",
        "d4370116d3a1cc83", "d477350ed25d77dc", "de869b1c8fe6b32a", "45a86cf7326225f4",
        "d0c98e894d03eddf", "1b23c56152aedf30", "a09acbc6f4ab7bbf", "6a95963b4f658831",
        "a77baba712f2a7d5", "1aadf810fb7fc31a", "30eb3d022defdd94", "d5aaf21f49fa0548",
    ],
    "plate_slot_rounded": [
        "e1beb9e7c9e52bce", "ce61dacf05b520a3", "6862921e76abee16", "b7d22884bea089b1",
        "f360d7b7ead9800d", "24860fcda4baa9bc", "4a776e7e9ed9bc43", "bcaa6356f20c2297",
        "42db2faaf3b6d8cb", "860fa77aa74fbe6e", "33c4fec5137b6bb9", "775eae882e6e60bc",
        "5e034628a13f0890", "ae39fc061f2ed74d", "29e33e368829595e", "de834d1b1bc597be",
        "2f1eda6b5aa05c62", "3d5690d5901fd123", "a753e82dcd7090d1", "61298da585b77ea7",
        "89ecb031e8c343b8", "7457e5b6ace2a8be", "90441556af771df9", "1002da0fad94db06",
        "ea4a02b8ff61d566", "ecae93dbdbc49af4", "7c4cd340b812c0ff", "6be3f158e53455be",
        "0edf2f672150d60a", "1c0f21cf3087e3f5", "1990ebed19883829", "d327de773da0a303",
    ],
    "l_bracket": [
        "55c94c60e488dd39", "836f24d7f13e76ff", "98f5ddbac59de5fb", "5a104f32b65abd16",
        "651ebd823cf4bf46", "c53e615656ba1959", "72d979db5ffc9ed4", "4faedfd73a7cceb7",
        "5a1722b3f262f9c5", "9b35a228ead07c91", "7f5bb074bc71e9df", "207b514bb28e5680",
        "8f09769d97c77a4a", "6ce4eb16a44c5202", "4ddad426acc20336", "c580d22a6efc4999",
        "65a46d9e3ccabe19", "ae9234a0ae869a2e", "b8b2ef77d548c773", "eca120ac71bb09ec",
        "3d25de79627ea240", "f4803c3727a44800", "045bd5709798e6d8", "75c64c27e3ca10b7",
        "03048899a4aead8b", "c90f74ba0ea89651", "02b0b8f913aad0e9", "a24607552cf07093",
        "8deeb7e423dd0ea3", "f67b7bef73d033d4", "df14bb0ec5c98c2a", "7a2bca99b45c3471",
    ],
    "stepped_block": [
        "4f35954c41e6ae9f", "abb30d4bd49b66b7", "41b42ed79c3fb075", "075deb05289b86ac",
        "d1c845dd0f5cce2e", "8009cba112aeb3f1", "99c9a15aec045dc0", "f178080b1364ee74",
        "2b73ed3569d82d12", "4e6db54b25f89886", "17b9fcdffef7c055", "3fc29a1b14244d92",
        "94e26736a3e1af43", "27cd5a74a8387098", "a5e441e2856be0a7", "463cf70f454ca5f7",
        "f8a3d39bd29f9224", "07ce14c86666bac6", "d687f0aa8f401b60", "33b6374b25bd66e9",
        "692b6b9cc553c068", "667c5519ab8f5224", "4562b2a3c0246134", "c7778b300530bd10",
        "158c314fabc55939", "9572d7e96060c5d1", "6b5d9a0f081b735d", "3c04cfb05588609a",
        "4e78f82c4d7f4851", "890979276788582a", "4a13ce341fc20b14", "ebec13909f6928c1",
    ],
    "flange": [
        "43c1713d764ac30e", "affa163988bd8573", "db8461da699d1bd5", "95d2431d6e182d58",
        "84abd6f630af0d5c", "35aee44f50afba95", "69e858942835027b", "ee3405491fa59863",
        "903cf1e3e9ddfc95", "3a7f72939a60e4f9", "6d0c2fef9e748423", "bda6960b71f8e7ce",
        "8b209e3a68c049fb", "c0a230b30abb0c24", "085bffa491842847", "28a75bf453b0c72e",
        "96f36ee1a624c09f", "b7e08e678152b89f", "2cbe26dcfe37647d", "6162ce35d5bbb3dd",
        "b32d6cf0396704a1", "619b1b9c67b53647", "5d00ef71a2b17a16", "8979ae73612dcd7b",
        "7097d4207d02f037", "e9f316371adb9dde", "6b07c2e06e203376", "5a519829b4e06496",
        "fc676a039a644532", "da3898d29a59b7c5", "566ef4911af14dd6", "02e14d27607f473d",
    ],
    "block_pocket_boss": [
        "b4f4307cdf3509c2", "fb8f048902874a87", "947087f025aaaa78", "67789642929f2356",
        "4343b00957b8e08f", "493ee4309085a91c", "1a923cd0966126e6", "7e607b946342dcb2",
        "3779204ef5832973", "56aaa847b4dc073c", "26ba92184e135554", "38ad2730658ee9fe",
        "e01a3be23b060409", "14b4f6f189535198", "71c1041656ad3ce5", "fc2301394be1a8e2",
        "87ea8284e0503ecd", "76d4ac8dafb402f2", "91532f6c10ad753e", "8459daaa354a9f1d",
        "ea7b8f535c9dd5bc", "025f1d3e64c9a03c", "b65550c7e8d9128e", "c4ffd28d91e8cc0b",
        "a0e85cdc38b653f0", "f6575c0a9f1b2dbe", "d60482ff816f60fc", "1d2717290e84ecfb",
        "d4e3efd7468a2352", "1e47996f8125da75", "df36eb4f484a0534", "4a36cf5fd1b25272",
    ],
}


def test_families_are_the_recorded_ones():
    assert list(GOLDEN) == list(FAMILIES)


@pytest.mark.parametrize("family", FAMILIES)
def test_generator_seeds_0_to_31_unchanged(family):
    got = [sample_hash(generate(seed, family)) for seed in range(32)]
    changed = [seed for seed in range(32) if got[seed] != GOLDEN[family][seed]]
    assert not changed, f"{family}: seeds {changed} changed"


# M4 (package V): one revolve per part (generator.generate_revolve, the 'revolve' variant of
# a_mesh_v2), seeds 0-7, recorded when the family was added. The six families above are unchanged.
GOLDEN_REVOLVE = {
    "plate_holes": [
        "25eca9191a86584c", "2549f1b5860aae9b", "04d81f2f600cfad3", "80e286c8a783da2b",
        "ab0735239ce4966e", "dc4b5f5660847b44", "ce7758e05d1db4d3", "5eeef1ce8bb4d38a",
    ],
    "plate_slot_rounded": [
        "537a47773f64e731", "ca368af8ccf0c5bf", "428195a78af1e669", "f91879c4522b4b53",
        "6dbbdf85084b19f7", "0554fa61679ba2fb", "39e4431704a0df89", "1b97be98d1c352e4",
    ],
    "l_bracket": [
        "47be9ebc3ae25d31", "66491a58f63f478e", "ac44d37b99d3b423", "8ab1f63fb58e0bde",
        "e9435c97d5da63a1", "4369d801482c18f4", "81c17694151ef3b5", "0b349dc5d2e55668",
    ],
    "stepped_block": [
        "8c514af0730424d9", "973794260a75bd0b", "74d3c4e0ef497395", "39a7e80b5c7487b1",
        "74efee4ee61b7ec2", "85549775c1f84e73", "275af4e9010632d8", "c2dadad4dd332e5e",
    ],
    "flange": [
        "89fe4729f811291c", "06a85eeb51fd3b19", "cd4f39dfccb493a9", "e425224b9337f93c",
        "61428e7ccb1ad836", "7784f9f199712fca", "dad7d23f413b25cb", "bd807b0d92ffc4cd",
    ],
    "block_pocket_boss": [
        "6ea1b8630e49cf88", "a1391044ceb8fd9d", "06ac251949ed1407", "c6786a67b8d47262",
        "d0fa9d355e5dbbc2", "b766e0a24b1fc6e6", "77323d63266b7506", "560a069f6cba1f1a",
    ],
}


@pytest.mark.parametrize("family", FAMILIES)
def test_revolve_variant_seeds_0_to_7_unchanged(family):
    from cadflash.track_a.generator import generate_revolve

    got = [sample_hash(generate_revolve(seed, family)) for seed in range(8)]
    changed = [seed for seed in range(8) if got[seed] != GOLDEN_REVOLVE[family][seed]]
    assert not changed, f"{family} revolve: seeds {changed} changed"
