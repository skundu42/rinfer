class Rinfer < Formula
  desc "High-throughput unified AI inference engine for LLMs, VLMs, Audio, Embeddings, and Diffusion"
  homepage "https://github.com/skundu42/rinfer"
  version "0.3.0"
  license "Apache-2.0"

  on_macos do
    on_arm do
      url "https://github.com/skundu42/rinfer/releases/download/v0.3.0/rinfer-v0.3.0-aarch64-apple-darwin.tar.gz"
      sha256 "d4f752249d299320c5e2ddbebded30c48cc273024628ed0b2752affafb6b79d0"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/skundu42/rinfer/releases/download/v0.3.0/rinfer-v0.3.0-x86_64-unknown-linux-gnu-cpu.tar.gz"
      sha256 "296b51ecb77f1137ffa77a2575d3b666dcc45474c473b491cc41bf2906bae72c"
    end
  end

  def install
    bin.install "rinfer"
  end

  test do
    assert_match "rinfer", shell_output("#{bin}/rinfer --version")
  end
end
