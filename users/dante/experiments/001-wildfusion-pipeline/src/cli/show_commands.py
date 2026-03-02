import typer
from .app import app

@app.command()
def show_commands():
    """Show all valid commands in CLI"""
    typer.echo("Commands for Extractor-Similarity:\n")

    typer.secho("Global Extractors:", fg=typer.colors.GREEN, bold=True)
    typer.echo(
        "  • MegaDescriptor: megadescriptor-t-224, megadescriptor-s-224, " "megadescriptor-b-224, megadescriptor-l-224, megadescriptor-l-384"
    )
    typer.echo(
        "  • DINOv2: dinov2-vits14, dinov2-vitb14, dinov2-vitl14 "
        "(+ reg4: dinov2-vits14-reg4, dinov2-vitb14-reg4, dinov2-vitl14-reg4)"
    )
    typer.echo(
        "  • DINOv3: dinov3-vits16 (dinov3-s), dinov3-vitb16 (dinov3-b), " "dinov3-vith16plus (dinov3-h+), dinov3-vit7b16 (dinov3-7b)"
    )
    typer.echo("  • CLIP: clip-vit-b-32")
    typer.echo("    Compatible similarities: cosine\n")

    typer.secho("Local Extractors:", fg=typer.colors.CYAN, bold=True)
    typer.echo("  • superpoint, disk, aliked, sift")
    typer.echo("    Compatible similarities: lightglue\n")

    typer.secho("Examples:", fg=typer.colors.YELLOW, bold=True)
    typer.echo("  tbd")

    
