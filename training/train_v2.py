from pathlib import Path
import training.train as trainer

BASE = Path.home() / "QuillPairData"

trainer.DATA = BASE / "real" / "mendeley-v1"
trainer.ROOT = BASE / "v2"

trainer.EPOCHS = 20
trainer.BATCH_SIZE = 16
trainer.LEARNING_RATE = 0.001
trainer.PATIENCE = 5

if __name__ == "__main__":
    print("=" * 60)
    print("QUILLPAIR V2 - REAL SIGNATURE TRAINING")
    print("=" * 60)

    if not (trainer.DATA / "train" / "pairs.csv").is_file():
        raise FileNotFoundError("Training dataset missing.")

    print("Dataset:", trainer.DATA)
    print("Output:", trainer.ROOT)
    print("Training from scratch")
    print("V1 checkpoint preserved")

    trainer.main()
