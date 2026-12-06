# Evidence files of the D6 proxy runs (PR #1046)

These are the 7 files that back the numbers in `teams/01-data-a/mix/d6_mix_v1.md` and `teams/01-data-a/mix/results/d6_v1/`. They are kept in the repo, as TSAI asked on #1046 (6 Dec): no LFS, each file under 50 MB (27,481,221 bytes in all, the largest 10,823,570). They hold ids, counts, scores, hashes and run settings (and one small script in the D7 archive); no document text. Until now they sat on the `d6-v1` release of `sourav-dhar/era-v5-lab`; the sha256 values below are the ones of those release assets, and each file here was checked against them after the download.

Not to be confused with `teams/01-data-a/mix/results/d6_v1/evidence/`, which holds the leak, F2 and canary checks of the proxy shards.

## The 7 files

| file | bytes | sha256 | contents |
|---|---:|---|---|
| `d6_v1_docs.tar.gz` | 4,766,141 | `ade712ca8357588245effcd95808b90b2248f864b33bf935ab7bf662ef615b39` | Per-document scores of the 16 D6 runs: `<arm>/s<seed>/h1_docs.csv` and `h2_docs.csv.gz`. |
| `d6_v1_metrics.tar.gz` | 6,287,775 | `ab4807ef7afee03a94102a80e6756d8cd05471646fdaeea5363b0eb3f60c6268` | Training curves of the 16 D6 runs: `<arm>/s<seed>/metrics.jsonl` (one line per step, 6,103 steps). |
| `d6_v1_composition_B0_s1234.jsonl.gz` | 952,004 | `4a0f395997bb96f1d0cb61378b0b211fcc508eb020366eb6c0b60652357ff7c6` | Tokens per lane and pack for every step of one run (B0, seed 1234; the other runs did not write this file). |
| `d6_v1_check_docs.tar.gz` | 1,787,438 | `c3829e323b10ba79e0a75bbe6c6bd775e6105e03590181aa02cc735c7d14c6e1` | Per-document scores of the 6 check runs (W1 x 3 seeds, B0 seed 1236, Sswap x 2 seeds): `<arm>/s<seed>/eval/h1_docs.csv` and `h2_docs.csv.gz`. |
| `d5_runs_v2.tar.gz` | 1,913,231 | `6245aae03d9df01a5a15eaee8730e3536b94b111431efc49c01e209e66b096ae` | The D5 proxy runs (two weight files x seeds 1234, 1235, 1236): manifests, sampler and score summaries, per-document scores, and `analysis.json` / `analysis_summary.csv`. |
| `d7_runs_v1.tar.gz` | 951,062 | `e8c6d0b9c836cca6510b7e0c2cffe85d5814dd702c1b4e576cd594583a2499a8` | The D7 proxy runs (seeds 1234, 1235, 1236): manifests, sampler and score summaries, per-document scores, `analysis.json` / `analysis_summary.csv`, and `recompute_d7.py`. |
| `d6_train_doc_ids.parquet` | 10,823,570 | `327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9` | `pack_id, shard_id, doc_id, n_tokens` of every document in the 40 train shards (1,012,619 documents), the table D5 used to build its weight files. |

Check from this folder: `shasum -a 256 <file>` and compare with the table.

## The run manifests were scrubbed of the device name only

The 22 files `teams/01-data-a/mix/results/d6_v1/runs/<arm>/s<seed>/run_manifest.json` (16 D6 runs and 6 check runs) had one field that names the GPU model, `device_name`. It was changed to `"one 80 GB GPU"` in each of them, as TSAI asked on #1046. No other field was changed: after the edit each file was read as JSON next to its old copy, and the two are equal once `device_name` is set to the same value in the old one; the git diff is one line per file. The sha256 values of the old and the new files are in this one table (the old value is the sha256 of the file as it was committed in `fe602aeb`, which had not been edited since the Modal run wrote it). `results/d6_v1/analysis/check/check.json` records the pre-scrub manifest sha256 for 8 runs (B0 s1234, s1235 and s1236; W1 s1234, s1235 and s1236; Sswap s1234 and s1235); those 8 values are the "old" column of the table above, and rerunning `d6_v1_check.py` gives the "new" ones with every other number unchanged.

| arm | seed | old sha256 | new sha256 |
|---|---|---|---|
| Aup | s1234 | `115c96d32d87fa971567f30468313f5010f8135d829d8273568c81ef367c8b7a` | `7a84754b54a32afe21c35a66356c020d62303da8283861616aeab49edb03a252` |
| Aup | s1235 | `91c4244533605e35a9cb156ad29242077179367df86163ba5d135274c33b85ef` | `b74be7f30149642613aae878f8f1e0df949451342ae6b5219180456be9066965` |
| B0 | s1234 | `1442ae42822005b6df22eddc62c8bae72883c86cf358851048060b56df707b7e` | `300a05f83388912bb561dd8a658ecbcf1a16ddc871371eb755b9924c850b97ef` |
| B0 | s1235 | `4638c91afbec556775a4e6ff806b2eb6c3250c38e94e70e712b4865533ff0392` | `ab9779ec20ece3dd2abd1c634e86a58966f750e4cd12804d23b26a13e91e9ca2` |
| B0 | s1236 | `7b0958c35d93efc911b91ab791e5971ac055a06a412b150a2b07beec74dec0fd` | `949c8dc102e77d6dd0fb6fbd926c6ce5675da55e1a6f27ce907c575fa8b6aedd` |
| Cdn | s1234 | `8bda515f9d4b75f2dcd81e399843de48b411c28bdc514a8139dcf2dc16022c6a` | `85ac6cca4dd14f97b688bcac5781a2a610de553f4ccac9971c45c56507dae3eb` |
| Cdn | s1235 | `4fe3a443b94c30cb68f2e278e40adcaa339ff972e46458dcfd95b4dd4598f925` | `5858aa37f89e8531311a6ce33d44aaa677147fc2275541e2322cd030f5c10b59` |
| Cup | s1234 | `b8c9a9d176a67bef6d22c6a84f434f33a2a62ad3f63e4261094863afb3c97d4b` | `9b0e26b9e78a6504b02c98d8650e9c10d4d859f4f9448ee1ebd99c588872b947` |
| Cup | s1235 | `2ff0e2d61b397767a33c3a629620b3dfcf84beb22cff8feb0d7894c841e00e85` | `7a1388a8ba8a96f691a345c59f903593dfdc5f0bf1c957ea4f1f4c2954b832e0` |
| E30C42 | s1234 | `623148c188a29fcaceeab5761d81c1be093ec98b58b8104303d340509977f19d` | `4dca95bd5dfe5370ed47732f285a9c92065e9a2012ff0277ab973ce75c75c71b` |
| E30C42 | s1235 | `82c8484b9023894116eb1bb55f8712f2a0492574ab1b75f3281a3d8bf7e3ce91` | `6fe29cf0f57670a05cce1bb8be4c2bb49e5434c210f2bd13886f60a36c68ac9d` |
| Eup | s1234 | `a592ce894444bcedf8c967fef5b8b2e3a70e8552871196608b0b00aa30d8938b` | `e480ba590050d5143b4f518a3f1b38f254168726baa9b5957d683c28241fa043` |
| Eup | s1235 | `cfd5cd9e73dc1a35cf01997ae9b62d9a4227200698c29ba664110ca4c8127b6b` | `60b869d0afaaaf5105dba8a0b832f36d6031110b964fff2ad40ecabd37a4d345` |
| Mup | s1234 | `40005867982c22b1f14988239622f5fcaf57c62d96a8b0e0995c3d676b1a08cb` | `ef658aa2bfcf98bc91e755797a93abcc0e76582c8d2a697827a59ed4a479f843` |
| Mup | s1235 | `c6e37e1eb94e83750763159f6c08df691f48c31fe1481fa4cc34a92ec416b442` | `d6bd561098586155a3b06fb022544a59066a8096b0e6c65d2b4d060827ebf54e` |
| Sswap | s1234 | `023e3917843653f5a2107d1152e04c60520a828047fc910e49d6607673b62ddd` | `6a38591fe11287666bf98c3cfe6a2e40eec020e46d756055678fb17d0cd119b2` |
| Sswap | s1235 | `1ff08d976de4df0af1bc3bbf41340f236cf3b3e1038d6e4011daa29d7311f2bb` | `9cd8e04c2eb0b453cbdafbf62a2ec82a29db65413d2861ea354ef686c8bda78a` |
| Sup | s1234 | `7db878fc92e51ff40fd07ca65e778f97f2652c5576a30070015c1856caacc2b2` | `90a3b5971f4cc425d733972025122428909b312461ca8909a4ead34507e27233` |
| Sup | s1235 | `4ec341b2e73c48579cff78aa0345c31cbe0e800a4674d8f0a7af634dec31df39` | `641f2f3bed4c6e864de5bad9d262e634174320ee01bfc4efcf9d151c3e2e1a44` |
| W1 | s1234 | `38e66de75a97a7f10155c5ce29d8d593d3355dfb9f31e89787ce25f0265ee0ee` | `396b6623c5e820b23668815772c18d07c8ac69c1154f5d0533a2dd3988cc7154` |
| W1 | s1235 | `4ffc95c8d01f272f875c7386026a23dbe8fca53d8c87b62810cba91d8b4aa53c` | `0c8e795c2cf440deb4d29b1c48b88358fb3965a2285c9fd20941d3475f2a055e` |
| W1 | s1236 | `ca00a74dc0d522460a68492efa668eec8406c9ac36109b0b76cc6fb2496aaa18` | `6ea89815280d4a19d0cf737ba12a9ee97e988f4962c4cd8b1218e34f69e89137` |

The D5 and D7 archives are left as released, with the same sha256 as on the `d6-v1` release. They hold 9 more run manifests (6 in `d5_runs_v2.tar.gz`, 3 in `d7_runs_v1.tar.gz`) whose `device_name` values name a GPU model (8 name an H100, 1 an H200), and `recompute_d7.py` in the D7 archive has a default path in the author's home folder.
