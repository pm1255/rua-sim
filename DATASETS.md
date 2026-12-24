# Dataset placement

The RUA-Sim code repository stays small. Large training data lives on the server data disk.

| Dataset | Local source | Server data-disk path |
|---|---|---|
| World-model v1 | `tmp/wm/v1` and `tmp/wm/metadata` | `/data/datasets/rua-wm-v1` |

The synchronized dataset contains the training and held-out Parquet shards, episode metadata, raw demo samples, the DINO weight file and the associated metadata manifests. The verified archive SHA256 is `c89bc9b1698c7ceef8e60ee087ab43855fa3869cac7043e8cdb937ad0fc27322`.

The container can access the data disk through `/data/rua-sim/datasets` and `/workspace/rua-sim/datasets`, both of which point to `/data/datasets`.
