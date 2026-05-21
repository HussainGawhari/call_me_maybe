import click

# Decorators automatically wrap the function below
@click.command()
@click.option('--functions_definition', required=True, help='Path to definitions')
@click.option('--input', required=True, help='Path to test inputs')
@click.option('--output', required=True, help='Path for results')
def main(functions_definition: str, input: str, output: str) -> None:
    # Variables are passed directly into the function arguments!
    print(f"Reading: {input}")
    print(f"Writing: {output}")


if __name__ == "__main__":
    main()
