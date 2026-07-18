"""Minimal construction check that does not require a dataset."""

from ribrt import RIBRT


def main():
    model = RIBRT(
        num_classes=8,
        vision=True,
        local_uv=True,
        use_face_feat=True,
        backbone="ri_brt",
        transformer_layers=2,
        transformer_heads=4,
        transformer_hidden=64,
        use_joint_bias=True,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"RI-BRT construction succeeded; parameters={parameter_count:,}")


if __name__ == "__main__":
    main()
