class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.8.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.8.0/rinfer-v0.8.0-aarch64-apple-darwin.tar.gz"
      sha256 "fc88280f4d8ef6964fadf2660c49f39af9cdd3618423da79ac76569f0900ad70"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.8.0/rinfer-v0.8.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "305f998dfa99e68ce6c0f994f38a0b6e41c0e1cff275494b9fafe08b5375b2bc"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
