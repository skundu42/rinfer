class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.1.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.1.0/rinfer-v0.1.0-aarch64-apple-darwin.tar.gz"
      sha256 "f132220ab4c2c5eb8431b02d20f1b787fb9f02d819593a3199a8133c0b55219a"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.1.0/rinfer-v0.1.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "71eddd7410eec37747520fb6be0aa640ef72cc2e72084807624e84f17dba5cd5"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
