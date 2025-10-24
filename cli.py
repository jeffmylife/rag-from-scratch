import click
import json
import sys
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.markdown import Markdown
from rich import box

from rag_system import RAGSystem
from model_utils import format_model_name, get_model_display_name
from file_utils import (
    validate_file_path,
    read_text_file,
    find_text_files,
    get_file_info,
)

console = Console()


def create_rag_system(model: str = "gpt-4o-mini") -> RAGSystem:
    formatted_model = format_model_name(model)
    rag = RAGSystem(chat_model=formatted_model)
    
    if not rag.load():
        console.print("[yellow]⚠ No vector store found. Run 'rag add' to index documents.[/yellow]")
    
    return rag


@click.group()
def cli():
    pass


@cli.command()
@click.argument('question', type=str)
@click.option('--model', default='gpt-4o-mini', help='Chat model to use')
@click.option('--top-k', default=3, help='Number of context documents to retrieve')
@click.option('--threshold', default=0.0, type=float, help='Minimum similarity threshold')
def chat(question: str, model: str, top_k: int, threshold: float):
    console.print(Panel(question, title="[bold cyan]Question[/bold cyan]", border_style="cyan"))
    
    rag = create_rag_system(model)
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task1 = progress.add_task("[cyan]Searching knowledge base...", total=None)
            
            results = rag.search(question, top_k=top_k, threshold=threshold)
            
            progress.update(task1, completed=True)
            
            if not results:
                console.print("[yellow]⚠ No relevant documents found.[/yellow]")
                console.print(f"[dim]Try lowering the threshold (current: {threshold}) or add more documents.[/dim]")
                sys.exit(1)
            
            console.print(f"[green]✓[/green] Found {len(results)} relevant document(s)")
            
            task2 = progress.add_task("[cyan]Generating response...", total=None)
            
            answer, sources = rag.query(question, top_k=top_k, threshold=threshold)
            
            progress.update(task2, completed=True)
        
        console.print(f"\n[green]✓[/green] Response generated using [bold]{get_model_display_name(model)}[/bold]\n")
        
        console.print(Panel(answer, title="[bold green]Answer[/bold green]", border_style="green"))
        
        if sources:
            console.print("\n[bold]📚 Sources:[/bold]\n")
            for i, (doc, score, meta) in enumerate(sources, 1):
                preview = doc[:200] + "..." if len(doc) > 200 else doc
                category = meta.get('category', 'N/A') if meta else 'N/A'
                topic = meta.get('topic', 'N/A') if meta else 'N/A'
                
                console.print(f"[bold cyan]{i}.[/bold cyan] Similarity: [yellow]{score:.4f}[/yellow]")
                if category != 'N/A':
                    console.print(f"   Category: {category} | Topic: {topic}")
                console.print(f"   [dim]{preview}[/dim]\n")
    
    except Exception as e:
        console.print(f"[red]✗ Error: {str(e)}[/red]")
        sys.exit(1)


@cli.command()
@click.argument('query', type=str)
@click.option('--top-k', default=5, help='Number of results to return')
@click.option('--threshold', default=0.0, type=float, help='Minimum similarity threshold')
def search(query: str, top_k: int, threshold: float):
    console.print(Panel(query, title="[bold cyan]Search Query[/bold cyan]", border_style="cyan"))
    
    rag = create_rag_system()
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Searching...", total=None)
            
            results = rag.search(query, top_k=top_k, threshold=threshold)
            
            progress.update(task, completed=True)
        
        if not results:
            console.print("[yellow]⚠ No results found.[/yellow]")
            console.print(f"[dim]Try lowering the threshold (current: {threshold}) or add more documents.[/dim]")
            sys.exit(1)
        
        console.print(f"\n[green]✓[/green] Found {len(results)} result(s)\n")
        
        table = Table(show_header=True, header_style="bold magenta", box=box.ROUNDED)
        table.add_column("#", style="cyan", width=4)
        table.add_column("Score", style="yellow", width=8)
        table.add_column("Metadata", style="blue", width=20)
        table.add_column("Preview", style="white")
        
        for i, (doc, score, meta) in enumerate(results, 1):
            preview = doc[:100] + "..." if len(doc) > 100 else doc
            
            meta_str = ""
            if meta:
                if 'category' in meta:
                    meta_str += f"Cat: {meta['category']}\n"
                if 'topic' in meta:
                    meta_str += f"Topic: {meta['topic']}"
            
            table.add_row(
                str(i),
                f"{score:.4f}",
                meta_str or "N/A",
                preview
            )
        
        console.print(table)
    
    except Exception as e:
        console.print(f"[red]✗ Error: {str(e)}[/red]")
        sys.exit(1)


@cli.command()
@click.option('--file', type=click.Path(exists=True), help='Add document from file')
@click.option('--text', type=str, help='Add document from text')
@click.option('--metadata', type=str, help='JSON metadata (e.g., \'{"category": "ai"}\')')
def add(file: Optional[str], text: Optional[str], metadata: Optional[str]):
    if not file and not text:
        console.print("[red]✗ Error: Must specify either --file or --text[/red]")
        sys.exit(1)
    
    if file and text:
        console.print("[red]✗ Error: Cannot specify both --file and --text[/red]")
        sys.exit(1)
    
    rag = create_rag_system()
    
    parsed_metadata = {}
    if metadata:
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError:
            console.print("[red]✗ Error: Invalid JSON in metadata[/red]")
            sys.exit(1)
    
    try:
        if file:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task1 = progress.add_task(f"[cyan]Validating file: {Path(file).name}...", total=None)
                
                is_valid, message = validate_file_path(file)
                
                if not is_valid:
                    progress.stop()
                    console.print(f"[red]✗ {message}[/red]")
                    
                    info = get_file_info(file)
                    if info.get('is_blocked'):
                        console.print("\n[yellow]Blocked file types:[/yellow]")
                        console.print("[dim].pdf, .doc, .docx, .png, .jpg, .zip, .tar, .exe, etc.[/dim]")
                    
                    sys.exit(1)
                
                progress.update(task1, completed=True)
                console.print(f"[green]✓[/green] File type allowed: {Path(file).suffix}")
                
                task2 = progress.add_task("[cyan]Reading file content...", total=None)
                
                success, content = read_text_file(file)
                
                if not success:
                    progress.stop()
                    console.print(f"[red]✗ {content}[/red]")
                    sys.exit(1)
                
                progress.update(task2, completed=True)
                console.print(f"[green]✓[/green] Read {len(content):,} characters")
                
                task3 = progress.add_task("[cyan]Generating embeddings...", total=None)
                
                rag.index_documents([content], [parsed_metadata] if parsed_metadata else None)
                
                progress.update(task3, completed=True)
                
                task4 = progress.add_task("[cyan]Saving to vector store...", total=None)
                
                rag.save()
                
                progress.update(task4, completed=True)
            
            console.print(f"\n[green]✓ Document indexed successfully from: {Path(file).name}[/green]")
        
        else:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task1 = progress.add_task("[cyan]Generating embeddings...", total=None)
                
                rag.index_documents([text], [parsed_metadata] if parsed_metadata else None)
                
                progress.update(task1, completed=True)
                
                task2 = progress.add_task("[cyan]Saving to vector store...", total=None)
                
                rag.save()
                
                progress.update(task2, completed=True)
            
            preview = text[:100] + "..." if len(text) > 100 else text
            console.print(f"\n[green]✓ Document indexed successfully[/green]")
            console.print(f"[dim]Preview: {preview}[/dim]")
    
    except Exception as e:
        console.print(f"[red]✗ Error: {str(e)}[/red]")
        sys.exit(1)


@cli.command(name='add-bulk')
@click.argument('directory', type=click.Path(exists=True))
@click.option('--pattern', default='*', help='File pattern (e.g., "*.txt")')
@click.option('--recursive', is_flag=True, help='Search recursively')
def add_bulk(directory: str, pattern: str, recursive: bool):
    console.print(f"[cyan]Scanning directory: {directory}[/cyan]")
    console.print(f"[dim]Pattern: {pattern} | Recursive: {recursive}[/dim]\n")
    
    rag = create_rag_system()
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Finding text files...", total=None)
            
            files = find_text_files(directory, pattern, recursive)
            
            progress.update(task, completed=True)
        
        if not files:
            console.print("[yellow]⚠ No text files found matching the criteria.[/yellow]")
            sys.exit(1)
        
        console.print(f"[green]✓[/green] Found {len(files)} file(s)\n")
        
        documents = []
        metadata_list = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            for file_path in files:
                task = progress.add_task(f"[cyan]Reading {Path(file_path).name}...", total=None)
                
                success, content = read_text_file(file_path)
                
                if success:
                    documents.append(content)
                    metadata_list.append({
                        'source': file_path,
                        'filename': Path(file_path).name,
                    })
                    progress.update(task, completed=True)
                else:
                    progress.update(task, completed=True)
                    console.print(f"[yellow]⚠ Skipped {file_path}: {content}[/yellow]")
        
        if not documents:
            console.print("[yellow]⚠ No documents were successfully read.[/yellow]")
            sys.exit(1)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task1 = progress.add_task(f"[cyan]Generating embeddings for {len(documents)} documents...", total=None)
            
            rag.index_documents(documents, metadata_list)
            
            progress.update(task1, completed=True)
            
            task2 = progress.add_task("[cyan]Saving to vector store...", total=None)
            
            rag.save()
            
            progress.update(task2, completed=True)
        
        console.print(f"\n[green]✓ Successfully indexed {len(documents)} document(s)[/green]")
    
    except Exception as e:
        console.print(f"[red]✗ Error: {str(e)}[/red]")
        sys.exit(1)


@cli.command(name='list')
@click.option('--limit', default=10, help='Maximum documents to show')
def list_docs(limit: int):
    rag = create_rag_system()
    
    stats = rag.get_stats()
    total_docs = stats['num_documents']
    
    if total_docs == 0:
        console.print("[yellow]⚠ No documents in vector store.[/yellow]")
        console.print("[dim]Run 'rag add' to index documents.[/dim]")
        sys.exit(1)
    
    console.print(f"\n[bold]Total Documents:[/bold] {total_docs}")
    console.print(f"[dim]Showing first {min(limit, total_docs)} document(s)[/dim]\n")
    
    table = Table(show_header=True, header_style="bold magenta", box=box.ROUNDED)
    table.add_column("#", style="cyan", width=4)
    table.add_column("Preview", style="white", width=60)
    table.add_column("Metadata", style="blue", width=30)
    
    for i, (doc, meta) in enumerate(zip(rag.vector_store.documents[:limit], rag.vector_store.metadata[:limit]), 1):
        preview = doc[:100] + "..." if len(doc) > 100 else doc
        
        meta_str = ""
        if meta:
            for key, value in meta.items():
                meta_str += f"{key}: {value}\n"
        
        table.add_row(str(i), preview, meta_str.strip() or "N/A")
    
    console.print(table)
    
    if total_docs > limit:
        console.print(f"\n[dim]... and {total_docs - limit} more document(s)[/dim]")


@cli.command()
def info():
    rag = create_rag_system()
    
    stats = rag.get_stats()
    
    panel_content = f"""[bold cyan]Vector Store Statistics[/bold cyan]

[bold]Documents:[/bold] {stats['num_documents']:,}
[bold]Embedding Dimension:[/bold] {stats['embedding_dim']}
[bold]Storage Path:[/bold] {stats['storage_path']}

[bold cyan]Configuration[/bold cyan]

[bold]Embedding Model:[/bold] gemini-embedding-001
[bold]Default Chat Model:[/bold] gpt-4o-mini
[bold]Vector Similarity:[/bold] Cosine similarity
[bold]Storage Type:[/bold] Pickle file (in-memory)
"""
    
    console.print(Panel(panel_content, title="[bold]System Information[/bold]", border_style="green"))


@cli.command()
@click.option('--confirm', is_flag=True, help='Confirm deletion of all documents')
def clear(confirm: bool):
    if not confirm:
        console.print("[yellow]⚠ This will delete all documents from the vector store.[/yellow]")
        console.print("[dim]Use --confirm flag to proceed: rag clear --confirm[/dim]")
        sys.exit(1)
    
    rag = create_rag_system()
    
    stats = rag.get_stats()
    doc_count = stats['num_documents']
    
    if doc_count == 0:
        console.print("[yellow]⚠ Vector store is already empty.[/yellow]")
        sys.exit(0)
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Clearing {doc_count} document(s)...", total=None)
        
        rag.clear()
        rag.save()
        
        progress.update(task, completed=True)
    
    console.print(f"[green]✓ Cleared {doc_count} document(s) from vector store[/green]")


if __name__ == '__main__':
    cli()
