# Offline synthetic project for the managed CPU fixture.
contract_version = "0.20.0"
project          = "rook"

job "qualify" {
  inputs = {
    restore_test = "launch"
    fixture      = "fixture.json"
  }
}

job "train" {
  inputs = {
    entrypoint = "launch"
    # Restore qualification is bound by the owner.
    dataset    = "games/audited"
    output     = "rook/candidates"
  }
}
