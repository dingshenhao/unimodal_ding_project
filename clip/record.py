'''
    parser = argparse.ArgumentParser()

    # 数据相关：默认使用 prepare_all_data.py 生成的 JSON + merged_audio
    parser.add_argument("--data-json", type=str,
                        default=str(ROOT / "dataset" / "output_data.json"),
                        help="prepare_all_data.py 生成的统一 json")
    parser.add_argument("--audio-dir", type=str,
                        default=str(ROOT / "dataset" / "merged_audio"),
                        help="作为兜底的音频目录（若 json 里 audio_path 不存在则用 person.wav）")
    parser.add_argument("--audio-ext", type=str, default=".wav")

    # 模型路径（本地）
    parser.add_argument("--text-model-path", type=str,
                        default=str(ROOT / "Bert" / "models_sentence_bert_2"))
    parser.add_argument("--audio-model-path", type=str,
                        default=str(ROOT / "Wav" / "wav2vec"))
    parser.add_argument("--fallback-text-model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--proj-dim", type=int, default=256)

    # 训练参数
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--amp", action="store_true")

    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--strat-bins", type=int, default=5)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--base-seed", type=int, default=42)

    # Top-K & 保存
    parser.add_argument("--topk", type=int, default=10,
                        help="每折保留的最佳模型数量")
    parser.add_argument("--save-dir", type=str,
                        default=str(ROOT / "clip" / "best_model"),
                        help="统一保存 Top-K 模型（只存头部参数）的目录")
    parser.add_argument("--clean-save-dir", action="store_true",
                        help="运行前是否清空保存目录")

    parser.add_argument("--test-tolerance", type=float, default=0.02,
                        help="Top-K 内最终选择时，测试 RMSE 的相对容忍度（2%）")

    parser.add_argument("--split-per-group", action="store_true",
                        help="是否按 group（excellent_data/only1/only2/only3）各自 8:2 切分后再汇总")
'''
