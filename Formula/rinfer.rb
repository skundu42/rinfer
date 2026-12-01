class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.4.1"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.4.1/rinfer-v0.4.1-aarch64-apple-darwin.tar.gz"
      sha256 "2acc5e8de9408f93f88b896af746870c9557e54691abcc6e75300990125a56c7"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.4.1/rinfer-v0.4.1-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "b50ed53c2e9f5459fd81575125953e5c3d949332bea441e803be5f383a626799"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
