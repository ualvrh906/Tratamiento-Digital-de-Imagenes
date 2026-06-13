#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "C_Image.hpp"

// ─── Métodos ───────────────────────────────────────────────────────
void InicializarImagenReescalada(C_Image& imgOrigen, C_Image& imgDestino,
    float escalaX, float escalaY);

void calcularFactorEscala(C_Image& imgOrigen, float* escalaX, float* escalaY);

float splineBicubico(float x);

float sinc(float x);

float FiltroLanczos(float x, int a);

void ReescaladoVecinoMasCercano(C_Image& imgOrigen, C_Image& imgDestino,
    float escalaX, float escalaY);

void ReescaladoBilineal(C_Image& imgOrigen, C_Image& imgDestino,
    float escalaX, float escalaY);

void ReescaladoBicubica(C_Image& imgOrigen, C_Image& imgDestino,
    float escalaX, float escalaY);

void ReescaladoLanczos(C_Image& imgOrigen, C_Image& imgDestino,
    float escalaX, float escalaY);


void InicializarImagenReescalada(C_Image& imgOrigen, C_Image& imgDestino, float escalaX, float escalaY)
{
    // Calculamos las nuevas dimensiones usando los factores de escala
    long nuevasFilas = (long)(imgOrigen.RowN() * escalaY);
    long nuevasColumnas = (long)(imgOrigen.ColN() * escalaX);

    // Redimensionamos la imagen destino (firstRow, lastRow, firstCol, lastCol, defValue)
    // El valor por defecto (defValue) de los pixeles se inicializa a 0 (negro)
    imgDestino.Resize(0, nuevasFilas - 1, 0, nuevasColumnas - 1, 0);

    imgDestino.palette = imgOrigen.palette;
}

void ReescaladoVecinoMasCercano(C_Image& imgOrigen, C_Image& imgDestino, float escalaX, float escalaY)
{
    InicializarImagenReescalada(imgOrigen, imgDestino, escalaX, escalaY);

    for (long i = imgDestino.FirstRow(); i < imgDestino.LastRow(); i++)
    {
        for (long j = imgDestino.FirstCol(); j < imgDestino.LastCol(); j++)
        {
            //Correspondencia de coordenadas
            float filaDestino = i / escalaY;
            float colDestino = j / escalaX;

            //Redondeo
            long filaOrigenRedondeada = (long)(filaDestino + 0.5);
            long colOrigenRedondeada = (long)(colDestino + 0.5);

            //Asignacion
            imgDestino(i, j) = imgOrigen(filaOrigenRedondeada, colOrigenRedondeada, true);
        }
    }
}

void ReescaladoBilineal(C_Image& imgOrigen, C_Image& imgDestino, float escalaX, float escalaY)
{
    InicializarImagenReescalada(imgOrigen, imgDestino, escalaX, escalaY);

    for (long i = imgDestino.FirstRow(); i < imgDestino.LastRow(); i++)
    {
        for (long j = imgDestino.FirstCol(); j < imgDestino.LastCol(); j++)
        {
            //Correspondencia de coordenadas
            float filaDestino = i / escalaY;
            float colDestino = j / escalaX;

            // Coordenada pixel superior izquierda (Truncando al entero)
            long y1 = (long)filaDestino;
            long x1 = (long)colDestino;

            // Coordenada pixel inferior derecha
            long y2 = y1 + 1;
            long x2 = x1 + 1;

            double p11 = imgOrigen(y1, x1, true); // Arriba Izquierda
            double p12 = imgOrigen(y1, x2, true); // Arriba Derecha
            double p21 = imgOrigen(y2, x1, true); // Abajo Izquierda
            double p22 = imgOrigen(y2, x2, true); // Abajo Derecha

            float pesoY = filaDestino - y1;
            float pesoX = colDestino - x1;

            double interpolacionHorizontal1 = p11 * (1 - pesoX) + p12 * pesoX;
            double interpolacionHorizontal2 = p21 * (1 - pesoX) + p22 * pesoX;

            double valorFinal = interpolacionHorizontal1 * (1 - pesoY) + interpolacionHorizontal2 * pesoY;

            imgDestino(i, j) = (unsigned char)valorFinal;
        }
    }
}

float splineBicubico(float x) {
    x = fabs(x);
    float a = -0.5f; // Parámetro estándar hace parecer la expresion matematica a la funcion sinc

    //Si x está entre 0 y 1
    if (x <= 1.0f)
        return (a + 2.0f) * (x * x * x) - (a + 3.0f) * (x * x) + 1.0f;
    //Si x está entre 1 y 2
    else if (x < 2.0f)
        return a * (x * x * x) - 5.0f * a * (x * x) + 8.0f * a * x - 4.0f * a;
    //Si x es mayor o igual a 2
    else
        return 0.0f;
}


void ReescaladoBicubica(C_Image& imgOrigen, C_Image& imgDestino, float escalaX, float escalaY)
{
    InicializarImagenReescalada(imgOrigen, imgDestino, escalaX, escalaY);

    for (long i = imgDestino.FirstRow(); i < imgDestino.LastRow(); i++)
    {
        for (long j = imgDestino.FirstCol(); j < imgDestino.LastCol(); j++)
        {
            //Correspondencia de coordenadas
            float filaDestino = i / escalaY;
            float colDestino = j / escalaX;

            // Extraer la coordenada ancla superior izquierda (Truncando al entero)
            long y1 = (long)filaDestino - 1;
            long x1 = (long)colDestino - 1;

            double p11 = imgOrigen(y1, x1, true);
            double p12 = imgOrigen(y1, x1 + 1, true);
            double p13 = imgOrigen(y1, x1 + 2, true);
            double p14 = imgOrigen(y1, x1 + 3, true);
            double p21 = imgOrigen(y1 + 1, x1, true);
            double p22 = imgOrigen(y1 + 1, x1 + 1, true);
            double p23 = imgOrigen(y1 + 1, x1 + 2, true);
            double p24 = imgOrigen(y1 + 1, x1 + 3, true);
            double p31 = imgOrigen(y1 + 2, x1, true);
            double p32 = imgOrigen(y1 + 2, x1 + 1, true);
            double p33 = imgOrigen(y1 + 2, x1 + 2, true);
            double p34 = imgOrigen(y1 + 2, x1 + 3, true);
            double p41 = imgOrigen(y1 + 3, x1, true);
            double p42 = imgOrigen(y1 + 3, x1 + 1, true);
            double p43 = imgOrigen(y1 + 3, x1 + 2, true);
            double p44 = imgOrigen(y1 + 3, x1 + 3, true);

            float fraccY = filaDestino - (long)filaDestino;
            float fraccX = colDestino - (long)colDestino;

            //Pesos para Y
            float wY1 = splineBicubico(fraccY + 1.0f);  // Píxel en y1
            float wY2 = splineBicubico(fraccY);         // Píxel en y1+1
            float wY3 = splineBicubico(fraccY - 1.0f);  // Píxel en y1+2
            float wY4 = splineBicubico(fraccY - 2.0f);  // Píxel en y1+3

            //Pesos para X
            float wX1 = splineBicubico(fraccX + 1.0f);  // Píxel en x1
            float wX2 = splineBicubico(fraccX);         // Píxel en x1+1
            float wX3 = splineBicubico(fraccX - 1.0f);  // Píxel en x1+2
            float wX4 = splineBicubico(fraccX - 2.0f);  // Píxel en x1+3

            double fila1 = p11 * wX1 + p12 * wX2 + p13 * wX3 + p14 * wX4;
            double fila2 = p21 * wX1 + p22 * wX2 + p23 * wX3 + p24 * wX4;
            double fila3 = p31 * wX1 + p32 * wX2 + p33 * wX3 + p34 * wX4;
            double fila4 = p41 * wX1 + p42 * wX2 + p43 * wX3 + p44 * wX4;

            double valorFinal = fila1 * wY1 + fila2 * wY2 + fila3 * wY3 + fila4 * wY4;

            if (valorFinal < 0.0) valorFinal = 0.0;
            if (valorFinal > 255.0) valorFinal = 255.0;

            imgDestino(i, j) = (unsigned char)valorFinal;
        }
    }
}

float sinc(float x) {
    if (x == 0.0f) return 1.0f; // Evitar división por cero
    float pi_x = (float)M_PI * x;
    return sin(pi_x) / pi_x;
}

float FiltroLanczos(float x, int a) {
    x = fabs(x);
    if (x < a) {
        return sinc(x) * sinc(x / (float)a);
    }
    return 0.0f;
}


void ReescaladoLanczos(C_Image& imgOrigen, C_Image& imgDestino, float escalaX, float escalaY)
{
    InicializarImagenReescalada(imgOrigen, imgDestino, escalaX, escalaY);

    int a = 3; // Modifica esto a 2 o a 3 para probar calidades 

    for (long i = imgDestino.FirstRow(); i < imgDestino.LastRow(); i++)
    {
        for (long j = imgDestino.FirstCol(); j < imgDestino.LastCol(); j++)
        {
            float filaDestino = i / escalaY;
            float colDestino = j / escalaX;

            long f_int = (long)floor(filaDestino);
            long c_int = (long)floor(colDestino);

            float f_frac = filaDestino - f_int;
            float c_frac = colDestino - c_int;

            double sumaColor = 0.0;
            double sumaPesos = 0.0;

            // Recorremos la vecindad dictada por el radio a
            // Si a = 3, va desde -2 hasta 3 (6 filas x 6 columnas, 36 vecinos)
			// Si a = 2, va desde -1 hasta 2 (4 filas x 4 columnas, 16 vecinos) 
            for (int m = 1 - a; m <= a; m++) {

                // Distancia y peso vertical para la fila entera
                float pesoY = FiltroLanczos(m - f_frac, a);

                // Procesamos cada columna en esta fila
                for (int n = 1 - a; n <= a; n++) {

                    // Distancia y peso horizontal
                    float pesoX = FiltroLanczos(n - c_frac, a);

                    float pesoTotal = pesoX * pesoY;

                    long vecinoY = f_int + m;
                    long vecinoX = c_int + n;

                    double pixelColor = imgOrigen(vecinoY, vecinoX, true);
                    sumaColor += pixelColor * pesoTotal;
                    sumaPesos += pesoTotal;
                }
            }

            double valorFinal = (sumaPesos != 0.0) ? (sumaColor / sumaPesos) : 0.0;


            if (valorFinal < 0.0) valorFinal = 0.0;
            if (valorFinal > 255.0) valorFinal = 255.0;
            imgDestino(i, j) = (unsigned char)valorFinal;

        }
    }
}

void calcularFactorEscala(C_Image& imgOrigen, float* escalaX, float* escalaY) {
    long filasOrigen = imgOrigen.RowN();
    long columnasOrigen = imgOrigen.ColN();
    float aspectRatio = (float)columnasOrigen / filasOrigen;

    // Limpiar el buffer de entrada para evitar que saltos de línea pendientes afecten a los scanf
    int c;
    while ((c = getchar()) != '\n' && c != EOF);

    printf("Introduzca el tamanio de salida:\n");
    printf("\tFilas: ");
    long filasDestino;
    scanf_s("%ld", &filasDestino);

    printf("\tColumnas (Tamanio sugerido para mantener la relacion de aspecto (%f) %d columnas):", aspectRatio, (long)(aspectRatio * filasDestino));
    long columnasDestino;
    scanf_s("%ld", &columnasDestino);

    *escalaX = (float)columnasDestino / columnasOrigen;
    *escalaY = (float)filasDestino / filasOrigen;
}


int main()
{
    printf("--- Test de Reescalados ---\n");
    printf("Introduzca la ruta completa de la imagen sin comillas: \n");
	printf("Ejemplo: C:\\Users\\usuario\\TDI\\Run\\Imagen.bmp \n");

    char buf[256];
    scanf_s("%255s", buf, (unsigned)sizeof(buf));
    std::string ruta(buf);   // una sola conversión aquí, el resto todo string

    C_Image imgOrigen;
    C_Image imgDestino;

    imgOrigen.ReadBMP(buf);

    float escalaX;
    float escalaY;
    calcularFactorEscala(imgOrigen, &escalaX, &escalaY);

    printf("1. Ejecutando Vecino Mas Cercano...\n");
    ReescaladoVecinoMasCercano(imgOrigen, imgDestino, escalaX, escalaY);
    imgDestino.WriteBMP((ruta + "_Vecino.bmp").c_str());

    printf("2. Ejecutando Bilineal...\n");
    ReescaladoBilineal(imgOrigen, imgDestino, escalaX, escalaY);
    imgDestino.WriteBMP((ruta + "_Bilineal.bmp").c_str());

    printf("3. Ejecutando Bicubica...\n");
    ReescaladoBicubica(imgOrigen, imgDestino, escalaX, escalaY);
    imgDestino.WriteBMP((ruta + "_Bicubico.bmp").c_str());

    printf("4. Ejecutando Lanczos...\n");
    ReescaladoLanczos(imgOrigen, imgDestino, escalaX, escalaY);
    imgDestino.WriteBMP((ruta + "_Lanczos.bmp").c_str());

    printf("Fin Test Reescalados.\n");
    return 0;
}
