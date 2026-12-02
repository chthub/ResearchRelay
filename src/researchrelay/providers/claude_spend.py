"""Print the Anthropic provider's recorded USD total."""

from . import claude

if __name__ == "__main__":
    print(claude.ledger_total(claude.ledger_path()))
