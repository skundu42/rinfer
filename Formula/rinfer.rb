class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.2.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.2.0/rinfer-v0.2.0-aarch64-apple-darwin.tar.gz"
      sha256 "b8fc6efb3ceb60c440ad047bb13d42655144ed552c33b733d3938a5f9adf112b"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.2.0/rinfer-v0.2.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "3aab2734fe3a10fa597f91097f2fb02bf4c17db261150d2b751b8fc156800cbf"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
