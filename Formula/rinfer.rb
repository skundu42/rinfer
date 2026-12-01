class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.7.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.7.0/rinfer-v0.7.0-aarch64-apple-darwin.tar.gz"
      sha256 "b7f5db849ea63e9a63ef5df08b675af4dc102d05c480403edf37d8e6f88c264a"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.7.0/rinfer-v0.7.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "a9a2a4fcd61cd5a01c15330a0cb68c58c0fd2af3aaff1f79f3e2c2630c7aa357"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
