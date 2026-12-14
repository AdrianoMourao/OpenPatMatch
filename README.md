# OpenPatMatch

Ferramenta experimental de Pattern Matching geométrico baseada em Python, OpenCV e CustomTkinter.

## Requisitos

- Windows 10/11 (ou Linux com Tk instalado)
- Python 3.11.9
- Dependências listadas em `requirements.txt`

## Instalação no Windows

1. Extraia o ZIP para uma pasta local.
2. Confirme que o Python 3.11.9 está instalado e disponível pelo launcher `py`.
3. Execute `Instalar_dependencias.bat`.
4. Execute `Iniciar_OpenPatMatch.bat`.

Instalação manual:

```bash
py -3.11 -m pip install -r requirements.txt
py -3.11 app.py
```

## Fluxo de uso

### Treinamento
1. Abra a aba **Treinamento**.
2. Clique em **Abrir imagem de referência** ou **Usar câmera**. Na câmera, confira o preview e clique em **Capturar quadro**.
3. Arraste o mouse sobre o componente eletrônico para selecionar a ROI.
4. Ajuste a quantidade máxima de pontos e a sensibilidade de bordas.
5. Clique em **Treinar padrão**.
6. Confira o preview: os pontos coloridos são as bordas efetivamente aprendidas; a cor representa a orientação da borda.
7. Consulte o diagnóstico de pixels de borda, picos locais, pontos usados e cobertura espacial. Uma cobertura baixa indica uma ROI com geometria concentrada em uma única região.
8. Clique em **Salvar modelo** para gravar o arquivo `.npz`.

### Inspeção
1. Abra a aba **Inspeção**.
2. Clique em **Abrir imagem de inspeção** ou **Usar câmera** para capturar o quadro de inspeção.
3. Carregue um modelo `.npz`, se ainda não houver um treinado na sessão.
4. Arraste o mouse para selecionar a **ROI de busca**. Ela é obrigatória e somente essa área será processada.
5. Configure os intervalos de ângulo, escala, score e número máximo de ocorrências.
6. Clique em **Executar busca**.
6. Consulte as coordenadas, score, ângulo e escala.
7. Use **Exportar resultado** para salvar a imagem anotada.

### Tempo real
1. Carregue ou treine um modelo, capture/abra uma imagem de inspeção e selecione a **ROI de busca**.
2. Configure as faixas de ângulo, escala e score e clique em **Iniciar tempo real** na aba **Inspeção**.
3. O primeiro quadro realiza uma **aquisição** ampla; quando encontra o padrão, os quadros seguintes usam **refinamento local** em torno da última pose.
4. Clique em **Parar** antes de trocar de modelo ou executar uma busca única.

## Observações técnicas

Esta é uma implementação experimental própria, inspirada em princípios de correspondência por forma e orientação de gradientes. Não é uma implementação do algoritmo proprietário PatMax da Cognex e não deve ser considerada equivalente sem validação.

A implementação usa pontos de borda orientados, transformação por posição/rotação/escala, busca coarse-to-fine e refinamento de pose entre quadros. É uma implementação independente, inspirada apenas em conceitos públicos de modelos geométricos; não reproduz o algoritmo PatMax.

O score é uma medida interna de correspondência e deve ser calibrado com imagens representativas da aplicação. Não interprete automaticamente o score como probabilidade de detecção correta. A resposta usa magnitude de gradiente normalizada e orientação de borda sem polaridade, o que reduz a sensibilidade a brilho, contraste e inversão de contraste.

## Limitações conhecidas

A busca usa, por padrão, uma pirâmide coarse-to-fine: todas as hipóteses de ângulo e escala são avaliadas em meia resolução, e somente candidatos espacialmente distintos são refinados na resolução original. Desmarque **Busca piramidal acelerada** para usar o modo exaustivo, útil para comparação e depuração, mas significativamente mais lento.

Há refinamento subpixel somente da posição; ângulo e escala permanecem discretos, e a NMS usa distância entre centros. No tempo real, a perda da detecção aciona uma nova aquisição ampla no próximo quadro, que pode ter latência superior ao refinamento local.

A captura utiliza a câmera de índice `0` exposta pelo OpenCV. Feche outros programas que estejam usando a webcam antes de abrir o preview.
