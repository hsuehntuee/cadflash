"""Generator regression: images for existing arguments must never change.

Hashes were recorded from the M0 generator before any M1 change (seeds 0..3, all
families, levels 0..3, size 512). New generator options must keep these outputs.
"""
import hashlib

import pytest

from cadflash.track_b.generator import generate

HASHES = {
    (0, "rounded_rect_plate_holes", 0): "300e11b82e1849d992d00ad438c25dd679a91ade7e01f5c62d56d705a769bf4c",
    (0, "rounded_rect_plate_holes", 1): "41cbbb8376259db3d36a2076a7e97c8b9408d415047e49fffdc816a15aa77a2b",
    (0, "rounded_rect_plate_holes", 2): "026bfc98c223a53b16bcd2e151c738ad920f5c051fd8396f52721cc4c0b0cbaa",
    (0, "rounded_rect_plate_holes", 3): "8225b8913b9d1c2cacbf1d80307e9b373d3f27735d97327d0151119c88fecdf3",
    (0, "stadium_slot", 0): "e197a420fc11ddc40b89f115dc2e59cc31d2a06909c0e48ad1daf914f35f4a2f",
    (0, "stadium_slot", 1): "49d949e6e34d1f35b0aa7f1937e9e645780e564361faf88ae1ca2171ee08d300",
    (0, "stadium_slot", 2): "3b0c06ab2c78b5d6d68aa738131f16008a86fe0bbf5f6767eaa70a2e3de8ef9f",
    (0, "stadium_slot", 3): "e46fad4b1536008ba49910dc779bcfc7c30b51e6984e8fbfab4efdc81f7fb2ca",
    (0, "l_bracket_filleted", 0): "c809eec364f5853fe8d386046c9fbde51d996f51baa2f0989a1082ddfab584fe",
    (0, "l_bracket_filleted", 1): "29d80f2f7b9fbd617b82bb7704f96ac69aa86841329ff84e3c68ce7bf299e309",
    (0, "l_bracket_filleted", 2): "bae9013e736ce9de1ad47a298b7039b05ea1e07c332a5a2f23b6bf07f60d7486",
    (0, "l_bracket_filleted", 3): "3cdb885c3594521ed317935406c605fa59b9d8f9215301c982846fc5f1276439",
    (0, "flange_ring_bolt_circle", 0): "ccc4854f0e794cce828c8348e3cb479c7d88a41e449911dbddf71c1665cdbcc3",
    (0, "flange_ring_bolt_circle", 1): "cf76de34d2af637ff68b9060abfa0bea4245da971da27275cfdf0274fc59fcd3",
    (0, "flange_ring_bolt_circle", 2): "21dce4b735ae4a2742bfe52a41f0e3fa505aa86b4c01ee9f379583deb4aa6746",
    (0, "flange_ring_bolt_circle", 3): "99441ef58970e23b04b41f8fc6753c76a9e893e56d7d43cdcf6edc54249cf8c3",
    (0, "polygon_center_hole", 0): "d3a43cd19588ee04bbb5d427159921a1f345e09387a83ed2290db93ba3d38221",
    (0, "polygon_center_hole", 1): "63fcbd5c0760af02477a7ae2638d00da1c305584104badce1f2a22f7d4d20286",
    (0, "polygon_center_hole", 2): "4afe0d1afd77bc808f0bf9104e2bbb1609f03c35aba861ca9f5a0ee788d7a84d",
    (0, "polygon_center_hole", 3): "6b3228191459e34d8b4b12f920aa50279df47cb81643f9efc91131be4c98033a",
    (0, "plate_rect_window", 0): "d5dcee9ba3efe778d92e7f21bbfed77d3dfbd6637baa56c26252ca0d02f6fb82",
    (0, "plate_rect_window", 1): "10a4c79a1fb3fd888ca0fb05c64c4542183f42af8064a04e178493d166535473",
    (0, "plate_rect_window", 2): "caa05d5e8d9846a66a4055f18536f07baa07b361942d7e9d55a69b6a9e80846b",
    (0, "plate_rect_window", 3): "abb2de9696a906d82f8383d02b58f8f066ec06a25ecdc753cb9ec6552a3b5dc7",
    (1, "rounded_rect_plate_holes", 0): "1eb7b3cf6b8a1f899aefec92e9db0d0c2954b8909de37bdd57aa3b7a5bdc6be4",
    (1, "rounded_rect_plate_holes", 1): "c16fb718955b0d42924c72fb7173b28a14da33e72cdf35a1962715990245161b",
    (1, "rounded_rect_plate_holes", 2): "77501268712a5d9576c18d1d1ed4063ed6222395aa51cf80be73adabe4f6f82f",
    (1, "rounded_rect_plate_holes", 3): "adaa6ed535d545d5130cd63d9daa699958f9a7b000bb964075b30d4c34223610",
    (1, "stadium_slot", 0): "38e02f40a4535b65d2e69afe855b6546c09c79384855a468f2160e2da8f147f2",
    (1, "stadium_slot", 1): "54bebabdd30c56afb0987af6727827b54d663b235a830edb2dd862bc61f7b444",
    (1, "stadium_slot", 2): "26286e764b025a83437525a6b06eed762d907b50e167ab2dfd1c4a5c81fcfa34",
    (1, "stadium_slot", 3): "b8be38eca4635f9f35b19c835153f460ec112ea21e66d4cc43c699e3f948f41d",
    (1, "l_bracket_filleted", 0): "084227cdef3935a42c3d6f9083c27e68fc957c1f37cc052459318a2f0a4d4914",
    (1, "l_bracket_filleted", 1): "313ebb6fee043eb3cf88e27170180748d9206b887fa62913657e8a05f4beb096",
    (1, "l_bracket_filleted", 2): "272d0796490999aaceaab436e8d2ea0bae48af2f116975eb41376ec58778e72a",
    (1, "l_bracket_filleted", 3): "c19de0fcff8bbaed408c661dc9c64ac6bd3f84b1564f11a99b6016283f4af8b2",
    (1, "flange_ring_bolt_circle", 0): "48ee08441da07a74ee57a90decb412032a1009813b8f5dd36f66ad7c53d3e3b5",
    (1, "flange_ring_bolt_circle", 1): "5459935ca082531bd6228290e31521a3f152bef3000219416aa0c35fc1261f31",
    (1, "flange_ring_bolt_circle", 2): "f0320f944cc7c828124e9dd0482a869bd15bf8f55db55dbb6261f21eae0f2eb1",
    (1, "flange_ring_bolt_circle", 3): "c1440f6beac59640a425f3fcd443f7c13bbd99d7cd77a144a83416d4e89163ee",
    (1, "polygon_center_hole", 0): "182e03640aa813727512ce7c9ee4c27f4ab599b8125a87fad1ad5a9510a368aa",
    (1, "polygon_center_hole", 1): "3982d9213dd24a84f4865fe6abba3d22cf2fa333239c199e6e2fd628891bb5d1",
    (1, "polygon_center_hole", 2): "0edc8c2af212dca99c6d3fded3205164de2dda17ffcd70d6e36d23dbf09ed317",
    (1, "polygon_center_hole", 3): "11fcb2edee2b536e5e43c1d27451f3f15e4f6618ad77bbb34def8fb784770f4f",
    (1, "plate_rect_window", 0): "14113f4810b3838adb05fc231b05cb5c6d0b8c4a38c264cb85bee30c8acd4976",
    (1, "plate_rect_window", 1): "e40b66b56ff15489c0c53f8c9a34ea3ed87956d03fd2e9dfc271c04e6684b6d4",
    (1, "plate_rect_window", 2): "ddfcd6d88d31f020aa7e6aa9e289210988c4b6b67baa1bddeb81f5fa1a28276d",
    (1, "plate_rect_window", 3): "407f3eb4e637bed7a1565f0cfb35f50a89fa88dc41448b579b0d42e430354e15",
    (2, "rounded_rect_plate_holes", 0): "8b7de12f3c8d67c57631d23b4d68e33913d37564881e2a7734f5d44d87ddf4bf",
    (2, "rounded_rect_plate_holes", 1): "e00b1b9bdf366b555d158ae7b0f04519cb3f959bcd7332daf09840e158681bdd",
    (2, "rounded_rect_plate_holes", 2): "54b3dced487af993552f41b2adf5def945cecb55a9a796d03c76bd0af7e76b28",
    (2, "rounded_rect_plate_holes", 3): "ac9c423ed6996d8db82d2470b4b38fc013cb2e2bc873d69756f6af6ac47b1180",
    (2, "stadium_slot", 0): "b4a9b1124fecd0e425e5aeb2089c9755076667a097091b4e9986fddca2371a83",
    (2, "stadium_slot", 1): "dadf3013fa0920471d22a59b77ce51366398a123128b11e088718a41c91fa597",
    (2, "stadium_slot", 2): "9e9e8d94bcd3b1251182900d4618529c9a027622830c70637acc1ce64acf4fab",
    (2, "stadium_slot", 3): "aaafff3c5edf3e802602d606a2691a18641ef1e672c94aabd5c6a657bb3aded9",
    (2, "l_bracket_filleted", 0): "843c5f1960638f4c4a0a1a79e08e022a1c21ab1867fc6d107f1254d9eb890497",
    (2, "l_bracket_filleted", 1): "e6e04de7baa775b838b90113ecc0ee9f7d648c4869ea3ee76a3a64ec3159f2ee",
    (2, "l_bracket_filleted", 2): "6b9b07acadbf8c839affe873e56adea9516133381400fe9459ee81780b24da7a",
    (2, "l_bracket_filleted", 3): "9f5b1fe63e0275450c6a654449ed8998a78100ead786de56d622dc2267017ad4",
    (2, "flange_ring_bolt_circle", 0): "7b689300ec12dcf6e03d47f4e0a457be6317ee1b3efd1250909e1cdf59e54460",
    (2, "flange_ring_bolt_circle", 1): "715a146302658532f86e5a9cca8cf655b12294b10b71e77e113066442aa83994",
    (2, "flange_ring_bolt_circle", 2): "3b96134e6aa3286c048e869292a4fdb4e22c486d1c808c71ce76a8def71665a9",
    (2, "flange_ring_bolt_circle", 3): "1bb2785805ed197e5f15d69e0aac57ddfdeb513a143be78c1ea895ede4ce1ee8",
    (2, "polygon_center_hole", 0): "52a19f6cf1a6d76e8e7f79c908e020ff08d8dab3b6fad4ac2147cdb37f2de585",
    (2, "polygon_center_hole", 1): "5b955ec2403df766f10eee09d6f4ed1ca4e9f7725684771b7ddbc3d9ba84a4d7",
    (2, "polygon_center_hole", 2): "92d41181cd34fafa2ee3411b196f90232b31357039120ad55c086002aa353e82",
    (2, "polygon_center_hole", 3): "636c5be388f0b25ee8a76aa75ac21b8f8d6ea54a485e5efe36315dfcbbd0b34b",
    (2, "plate_rect_window", 0): "b212a7031d1432f0fc03b336ed53675bd0fded9f9b9627eebe106bc3ddcd0ac8",
    (2, "plate_rect_window", 1): "8e4a18a820604a859e9c95074283c127a4bec954e681ca466cfb7bd84529a41c",
    (2, "plate_rect_window", 2): "6cc473dd19b1905abc2b8f4fd8bddd8bd2ccb8660c4fa44f7ce8bb4f360e2a81",
    (2, "plate_rect_window", 3): "5e668a75c5d7f3c4513b031b0d70b6fc1c0c2b16c3871aba202825998af02e1c",
    (3, "rounded_rect_plate_holes", 0): "57b5ddbdc7b06a927c87d8d9dcd17bb78b414f59a958fec847702ef8d636c446",
    (3, "rounded_rect_plate_holes", 1): "ca5060841c69174d22c3e51184961c586ca8fc41f5f27f7dd2f11201565166f4",
    (3, "rounded_rect_plate_holes", 2): "9253aba80f64bf27b082df83ce5da812376c208027c05f9090b192b162e4b26a",
    (3, "rounded_rect_plate_holes", 3): "5b1b281d9c550d6e1cf2cd29bf9d5486d806883ccf554a0ac77c64944a1b533c",
    (3, "stadium_slot", 0): "a4b7ce53df71b03b87e170c1408878beba027e05582aef35d0ed415394d9d773",
    (3, "stadium_slot", 1): "f4a4ebefc5c9d8d00189b11506fe84d95555574ee76dda59d0b625298da32c86",
    (3, "stadium_slot", 2): "353edaea663b943b6b9da400c1448c635fcb3efa8f9df8626d458d4bb0ff5ff9",
    (3, "stadium_slot", 3): "35405878b2375b390ab2d2328ff6d5031af62ba23570b927175f213f4fe54d5f",
    (3, "l_bracket_filleted", 0): "8372a372ebc48a3bf67aa0854b4c90f38ed942e3b304a6de712e6a886e7f6df7",
    (3, "l_bracket_filleted", 1): "7d48149cf7aeee7b5f7f9031fa869808bc07c74dc39fb12293601beacd89c7dc",
    (3, "l_bracket_filleted", 2): "048d0700b38a1e6a54ae74ee3c49a726bcc276e37b6ffc98f3f134cee321d709",
    (3, "l_bracket_filleted", 3): "0a27ceb97aab6304c020711fad346c7418993c53071cdf4f65c00c1c608d2b66",
    (3, "flange_ring_bolt_circle", 0): "e5b268faf4db35907d55aa924efbc8d1280ffc8e425ada3f5f32c7320b8b4840",
    (3, "flange_ring_bolt_circle", 1): "13c1b3eeb99803baa549ebdc36652b5e6ef1d65da23ca81911a758f9f5a103ea",
    (3, "flange_ring_bolt_circle", 2): "66421d5b7b0d518859efe599437044c313829b23e3997145a2baecf18bfe66ee",
    (3, "flange_ring_bolt_circle", 3): "6dadacdecf56cf1330f4e69c1fbb867f3d8dd3aff84e1f0f9ca0dc0838c1e21c",
    (3, "polygon_center_hole", 0): "257216afb323c5ea0be8c9590bfeb4822fdfd3db9ffe9d8ff60063dececff7b1",
    (3, "polygon_center_hole", 1): "ebec0c4065a9487e07f0cccddf4d90252d04cdd93e755bf2286b94a23835f3c3",
    (3, "polygon_center_hole", 2): "c711aa27b309a46dbb89461452c6ee1933c86bf1e9c1424f18424bfe5658bb70",
    (3, "polygon_center_hole", 3): "0ddcedf693f22d248072479d48fbcf248d90934f6d0034e932c67df2cef56df7",
    (3, "plate_rect_window", 0): "e730d68abdcae6352190b7951b0ed072e649a3928edf9a287ed5003e5d958857",
    (3, "plate_rect_window", 1): "d60a79c5070faf2712908e8ce94573549dc41df696e5a8b8d83a2e1c69f132a3",
    (3, "plate_rect_window", 2): "85c9b26bd48f81d1a002e675500ccee789582b070823663eb08bd3a81abedf8d",
    (3, "plate_rect_window", 3): "061efa9fd1a13d3d8c71b0368275be2a8391dd4e495a09f34161218c7e22f63e",
}


# Exact alternative hashes for the 7 level-2/3 keys where geom.endpoint_pairs's unstable
# np.argsort(D, axis=None) breaks exact-zero distance ties in a different order across CPU
# SIMD paths (e.g. AVX2 vs AVX-512), permuting which sharp line-line corners receive overshoot.
ALT_HASHES = {
    (1, "l_bracket_filleted", 3): "563648125cd71c1c627801020f7d73733e30003f23da3d70680bf5a1facc9df5",
    (2, "l_bracket_filleted", 2): "187ae49567bc548d78b954da7d2ebd5c6eb09f4212abcaec0a2e93becfc56d92",
    (2, "l_bracket_filleted", 3): "cc54e94f489bc916f7a583fe32bfb061e9e89f0bda1405684ce9382ba4a9937d",
    (3, "l_bracket_filleted", 2): "7ee7f325eb539db1bf873bb5c8e19d0573bf17c99d1ff4007a63fa85d6b13a06",
    (3, "l_bracket_filleted", 3): "d51deb7f7b17784c0291b60833b930bf1792f1d53d493c5611fadb9d1556bbbc",
    (3, "plate_rect_window", 2): "6b08869be0026e5a5831e49d780d538d9922b7d762cf8f6963b02e80ebd11e19",
    (3, "plate_rect_window", 3): "142816b4d6f768ee42087d98fba6ff3d7f7731b7813bda44a16385ee3b9c6d25",
}


@pytest.mark.parametrize("key", sorted(HASHES))
def test_generator_image_unchanged(key):
    seed, family, level = key
    img = generate(seed, family, level, 512).image
    got = hashlib.sha256(img.tobytes()).hexdigest()
    expected = {HASHES[key]}
    if key in ALT_HASHES:
        expected.add(ALT_HASHES[key])
    assert got in expected
