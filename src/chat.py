from search import search_prompt


def main():
    ask = search_prompt()

    if not ask:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta:\n")

    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando chat.")
            break

        if not question:
            continue

        if question.lower() in {"sair", "exit", "quit"}:
            break

        answer = ask(question)
        print(f"RESPOSTA: {answer}\n")


if __name__ == "__main__":
    main()
