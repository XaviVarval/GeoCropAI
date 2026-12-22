# Investigación espectral

Esta carpeta aloja la evaluación experimental de otras especies vegetales,
incluida Cannabis sativa. No modifica los perfiles operacionales de cerezo ni
los artefactos de modelos vigentes.

Las bibliotecas originales están en `Biblioteca Espectral/` en la raíz local y
no se incluyen en las imágenes Docker. Antes de entrenar, registrar procedencia,
unidad de reflectancia, etiquetas, longitud de onda, mediciones repetidas y
particiones por planta para evitar fuga entre entrenamiento y prueba.

Secuencia propuesta:

1. Validar formato, metadatos, rangos, valores faltantes y distribución por especie.
2. Obtener funciones de respuesta espectral verificadas de WorldView-2,
   WorldView-3 y FASat-Charlie; documentar bandas sin cobertura suficiente.
3. Convolucionar cada firma con la respuesta de cada banda y comparar con
   reflectancia satelital tras armonización radiométrica.
4. Evaluar separabilidad por especie y clasificación con particiones por planta,
   ubicación y fecha; reportar intervalos y errores por clase.
5. Comparar con Random Forest y XGBoost. YOLO y U-Net quedan para una fase
   posterior con imágenes y anotaciones espaciales apropiadas.

No asumir que una firma foliar de laboratorio es equivalente a un píxel satelital:
la mezcla de dosel, suelo, atmósfera y geometría de adquisición requiere validación.
