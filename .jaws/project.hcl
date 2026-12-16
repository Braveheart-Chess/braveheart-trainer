contract_version = "0.22.0"
project          = "braveheart-trainer"

resource "braveheart-trainer" {
  uses        = "private-image"
  environment = "dev"
}

job "publish" {
  inputs = { repository = "braveheart-trainer" }
}

job "qualify" {
  inputs = {
    restore_test = "bin/qualify"
    fixture      = "fixtures/restore-small.json"
  }
}

job "train" {
  inputs = {
    entrypoint = "bin/train"
    # Restore qualification is bound by the owner.
    dataset    = "braveheart-trainer/fixtures"
    output     = "braveheart-trainer/candidates"
  }
}
